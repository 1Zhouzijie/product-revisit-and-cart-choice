"""Compute aggregate CSVs, retaining fitted probabilities only under work/."""

import argparse
import csv
from collections import defaultdict

import numpy as np

from . import ablation, behavior, calibration, metrics, redistribution
from .cohort import WORK
from .train import SITES, read_rows

BEHAVIOR = {
    "样本与门槛": "samples",
    "四档比例": "rates",
    "两端差异": "contrasts",
    "相邻档差异": "adjacent_bands",
    "后续四档比例": "followup_rates",
    "后续两端差异": "followup_contrasts",
    "入车与顺序分解": "entry_and_order",
    "补加率": "later_additions",
    "稳健性": "sensitivity",
}
PREDICTION = ["scores", "joint_loss", "by_seed"]


def write_tables(folder, tables):
    for name, rows in tables.items():
        path = folder / (name + ".csv")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def spline_tables(name, z, reps):
    common = {k: z[k] for k in ["index", "visitor", "label", "lag", "seeds"]}
    fits = {"M0": z["lr_without"], "M1": z["lr_with"], "M2": z["lr_spline"]}
    for a, b in [("M0", "M1"), ("M0", "M2"), ("M1", "M2")]:
        pair = dict(**common, lr_without=fits[a], lr_with=fits[b])
        for key, rows in zip(PREDICTION[:2], metrics.tables(name, pair, reps)[:2]):
            yield "spline/" + key, [dict(base=a, alternative=b, **r) for r in rows]


def score(folder=WORK, reps=5000):
    out = defaultdict(list)
    for windows in SITES.values():
        for name in windows:
            for condition in ("steps", "pace"):
                print(name, condition, flush=True)
                with np.load(folder / f"{condition}_{name}.npz", allow_pickle=False) as z:
                    results = metrics.tables(name, z, reps)
                    for key, rows in zip(PREDICTION, results):
                        out["prediction/" + key].extend(
                            dict(condition=condition, **r) for r in rows
                        )
                    if condition == "steps":
                        continue
                    for key, rows in spline_tables(name, z, reps):
                        out[key].extend(rows)
                    out["prediction/redistribution"].extend(redistribution.compare(name, z, reps))
                    out["behavior/observed_and_predicted"].extend(
                        calibration.compare(name, z, reps)
                    )
                    for key, rows in behavior.analyze(name, z, reps).items():
                        out["behavior/" + BEHAVIOR[key]].extend(rows)
    print("Retailrocket ablations", flush=True)
    out["ablation"] = ablation.ablate(read_rows("retailrocket", folder), reps)
    write_tables(folder / "results", out)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--draws", type=int, default=5000, help="Paired visitor resamples per window"
    )
    args = parser.parse_args()
    if args.draws < 1:
        parser.error("--draws must be positive")
    score(reps=args.draws)
