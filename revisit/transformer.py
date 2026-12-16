"""Shared encoder and two sigmoid heads, selected by joint validation loss."""

from collections import Counter
from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .models import CLOCK

MAX_CLICKS = 20
BATCH = 256


def make_tokens(rows, train_index):
    # Learn global identities from training inputs only; zero is padding, one unknown.
    counts = Counter()
    for i in train_index:
        counts.update(rows[i]["items"])
    vocab = {item: i + 2 for i, item in enumerate(sorted(k for k, n in counts.items() if n >= 5))}
    shape = (len(rows), MAX_CLICKS)
    ids = np.zeros(shape, dtype=np.int64)
    relative_ids = np.zeros(shape, dtype=np.int64)
    features = np.zeros((*shape, 3), dtype=np.float32)
    for i, row in enumerate(rows):
        items, times = row["items"], row["times"]
        assert 5 <= len(items) <= MAX_CLICKS and len(items) == len(times)
        assert all(b > a for a, b in zip(times, times[1:]))
        # Newest first. Every suffix token has the same encoding for both models.
        # Within-session labels detect repeated views even for unknown products.
        relative = {}
        for k, (item, timestamp) in enumerate(zip(reversed(items), reversed(times))):
            ids[i, k] = vocab.get(item, 1)
            relative_ids[i, k] = relative.setdefault(item, len(relative) + 1)
            age = (times[-1] - timestamp) / 1000.0
            next_gap = 0.0 if k == 0 else (times[-k] - timestamp) / 1000.0
            features[i, k] = (item == items[-1], np.log1p(age) / 5, np.log1p(next_gap) / 5)
    return (torch.from_numpy(ids), torch.from_numpy(relative_ids), torch.from_numpy(features)), len(
        vocab
    ) + 2


class RevisitTransformer(nn.Module):
    def __init__(self, n_products, n_features, train_rates):
        super().__init__()
        d = 32
        self.product = nn.Embedding(n_products, 8, padding_idx=0)
        self.identity = nn.Embedding(MAX_CLICKS + 1, 8, padding_idx=0)
        self.position = nn.Embedding(MAX_CLICKS, 8)
        self.input = nn.Linear(8 + 8 + 8 + 3, d)
        self.attention = nn.TransformerEncoderLayer(
            d, nhead=4, dim_feedforward=64, dropout=0.10, activation="gelu", batch_first=True
        )
        self.summary = nn.Sequential(nn.Linear(n_features, 24), nn.GELU())
        self.heads = nn.Sequential(
            nn.Linear(d + 24, 32), nn.GELU(), nn.Dropout(0.10), nn.Linear(32, 2)
        )
        with torch.no_grad():
            self.heads[-1].bias.copy_(torch.logit(torch.tensor(train_rates, dtype=torch.float32)))

    def forward(self, ids, rel, features, summary):
        positions = torch.arange(ids.shape[1])
        pos = self.position(positions).unsqueeze(0).expand(ids.shape[0], -1, -1)
        x = torch.cat((self.product(ids), self.identity(rel), pos, features), dim=-1)
        z = self.attention(self.input(x), src_key_padding_mask=(ids == 0))
        # Position zero is the most recent click, which identifies the target A.
        return self.heads(torch.cat((z[:, 0], self.summary(summary)), dim=1))


def split_losses(logits, label):
    positives = label != 0
    any_loss = F.binary_cross_entropy_with_logits(logits[:, 0], positives.float())
    if positives.any():
        choice_loss = F.binary_cross_entropy_with_logits(
            logits[positives, 1], (label[positives] == 1).float()
        )
    else:
        choice_loss = logits[:, 1].sum() * 0
    return any_loss, choice_loss


def tf_input(x, visible):
    summary = torch.tensor(x, dtype=torch.float32)
    if not visible:
        summary[:, CLOCK] = 0
    return summary


def fit(tokens, summary, labels, train, valid, vocab, seed, rates):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    norm = -rates * np.log(rates) - (1 - rates) * np.log1p(-rates)
    model = RevisitTransformer(vocab, summary.shape[1], rates)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)

    def forward(idx):
        return model(*(t[idx] for t in tokens), summary[idx])

    val_cart = valid[labels[valid].numpy() > 0]
    share = len(val_cart) / len(valid)
    best = np.inf
    best_epoch = 0
    for epoch in range(1, 23):
        model.train()
        order = rng.permutation(train)
        for start in range(0, len(order), BATCH):
            batch = order[start : start + BATCH]
            any_loss, choice_loss = split_losses(forward(batch), labels[batch])
            objective = 0.5 * (any_loss / norm[0] + choice_loss / norm[1])
            optimizer.zero_grad(set_to_none=True)
            objective.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3)
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            bce = torch.nn.functional.binary_cross_entropy_with_logits
            choice = bce(forward(val_cart)[:, 1], (labels[val_cart] == 1).float()).item()
            cart = bce(forward(valid)[:, 0], (labels[valid] > 0).float()).item()
        joint = cart + share * choice
        assert np.isfinite(joint)
        if joint < best - 1e-5:
            state = deepcopy(model.state_dict())
            best, best_epoch = joint, epoch
        if epoch - best_epoch >= 4:
            break
    return state


def train_pair(site, pace, rows, x, y, train, valid, tests, outputs):
    from .metrics import SEEDS

    tokens, vocab = make_tokens(rows, train)
    # Mask both token clocks in both arms. Only the summary may reveal T.
    tokens[-1][:, :, 1:] = 0
    labels = torch.from_numpy(y)
    cart = train[y[train] > 0]
    rate = len(cart) / len(train)
    if not pace and site != "marketplace":
        rate = (labels[train] > 0).float().mean().item()
    rates = np.array([rate, (y[cart] == 1).mean()])
    for arm, visible in [("without", False), ("with", True)]:
        summary = tf_input(x, visible)
        for seed in SEEDS:
            state = fit(tokens, summary, labels, train, valid, vocab, seed, rates)
            model = RevisitTransformer(vocab, summary.shape[1], rates)
            model.load_state_dict(state)
            model.eval()
            for name, test in tests.items():
                scores = []
                with torch.inference_mode():
                    for start in range(0, len(test), 512):
                        idx = test[start : start + 512]
                        scores.append(model(*(t[idx] for t in tokens), summary[idx]).sigmoid())
                outputs[name].setdefault("tf_" + arm, []).append(torch.cat(scores).numpy())
        for result in outputs.values():
            result["tf_" + arm] = np.stack(result["tf_" + arm])
