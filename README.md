# Product Revisit Timing and Consumers’ Add-to-Cart Choices

*An analysis of e-commerce clickstreams using a dual-task Transformer*

After revisiting a product, a shopper may add that product to the cart first or start with a different item. Both choices count toward the overall add-to-cart rate. **Similar cart rates can therefore conceal differences in which product shoppers choose first.**

We study the time between successive views of the same product within a session. Across **24,450 revisits** at three e-commerce sites, we ask how much this interval helps predict **whether shoppers add anything to the cart** and, if they do, **whether they add the revisited product first**.

At Retailrocket and in both test months at the REES46 cosmetics store, the revisit interval contributed significantly more to first-item choice. Logistic regression and a dual-task Transformer agreed after accounting for the number of intervening clicks and prior browsing pace. At the multi-category store, only 148 revisits led to a cart addition, leaving the difference between the two contributions uncertain.

[Study design](#study-design) · [Models](#models) · [Results](#results) · [Behavioral interpretation](#behavioral-interpretation) · [Reproducibility](#reproducibility)

## Study design

### Why distinguish cart addition from first-item choice?

[Dang, Ursu and Chintagunta (2026)](https://link.springer.com/article/10.1007/s11129-025-09304-8) linked shoppers’ motives for revisiting products to both revisit timing and product choice. Participants in their experiment had to choose one product. In the clickstreams studied here, shoppers could add several products or leave without adding any.

[Bucklin and Gupta](https://journals.sagepub.com/doi/10.1177/002224379202900205) distinguished purchase incidence from brand choice. We apply this distinction to cart additions. By making both predictions at the same point in the session, we can compare the value of the same time interval for the two decisions. We then use cart records to examine which differences in shopping behavior account for the pattern in the predictions.

### One prediction point per session

A gap of more than 30 minutes between events starts a new session. From the 5th through the 20th product view, we select the first return to a previously viewed product and call that product **A**. Earlier views may include repeats. All events through the prediction point must be product views with an unambiguous order.

In this Retailrocket session, the shopper viewed A at 650.1 seconds, viewed E, then returned to A at 703.8 seconds. We make both predictions at that second view of A. The shopper subsequently added A to the cart, followed by D.

![The shopper views B, C, D, A, E and A, then adds A and D to the cart. The two most recent views of A are 53.7 seconds apart.](assets/figures/01-revisit-interval.png)

**Figure 1. Prediction point and two intervals spanning the same number of clicks.** The horizontal positions show event order. Times are in seconds from the start of the session. Events to the right of the dashed line determine the outcomes.

- **Revisit interval `T`** is the time between the two most recent views of A. Here `T = 703.8 − 650.1 = 53.7` seconds.
- **Intervening click count `k`** is the number of product views between those two views of A. Only E intervenes, so `k = 1`.
- **Prior browsing time `P`** measures how long the preceding `k + 1` click intervals took. Both `C → D → A` and `A → E → A` span two intervals. The earlier path took `P = 650.1 − 184.3 = 465.8` seconds.

The earlier click on B matters. If the session had started at C, subtracting `P` from elapsed session time would reveal `T` exactly. The main analysis requires at least one earlier interval to prevent that shortcut.

### Outcomes and sample sizes

We follow each session from the revisit until it ends. An immediate repeat such as `A → A` has `k = 0`. If A and another item enter the cart simultaneously as the first addition, we exclude the session because the first item is ambiguous.

| Task | Probability | Sessions used for scoring |
| --- | --- | ---: |
| Any cart addition | *p* = probability of adding at least one item | 24,450 |
| First-item choice | *q* = probability of adding A first, given a cart addition | 4,969 |

The four test windows contained **19,481** revisits with no cart addition, **1,402** with A first and **3,567** with another item first. The session in Figure 1 counts as A first. Reversing the order of the two cart additions would change the first-item outcome while leaving the cart contents unchanged.

<details>
<summary>Sampling, chronological splits and the December holdout</summary>

The [cohort builder](revisit/cohort.py) removes duplicate events and excludes ambiguous returns. For REES46, it also drops sessions too close to either end of the monthly file to observe a 30-minute inactivity gap.

- **Retailrocket and the multi-category store.** We split eligible revisits chronologically into approximately 70% training, 10% validation and 20% testing. We exclude sessions from the earlier split if their 30-minute inactivity window reaches the next split. The multi-category sample retains whole visitors selected by a deterministic hash.
- **Cosmetics store.** We trained and validated on October 2019 data using an approximately 80/20 split. We explored the November sample, then fixed the models and primary comparison before evaluating December. Both months use the same October fits.

Of 46,524 eligible test revisits, 24,450 had enough history for the prior-pace comparison. A cart addition followed 4,969 of them.

</details>

<details>
<summary>Overview of the three stages of the analysis</summary>

![The analysis proceeds from feature ablation to separate prediction gains and then compares predicted choices with cart records.](assets/figures/02-study-design.png)

**Figure 2. Study design.** We first compare four browsing features, then measure the predictive contribution of the revisit interval and examine the corresponding choices in cart records.

</details>

## Models

### Why focus on elapsed time?

We first removed one feature at a time from a [logistic regression on Retailrocket](results/ablation.csv) and refitted it on data preceding each of four non-overlapping test periods. We compared the revisit interval, the number of views of A, the number of distinct other products, and the largest number of repeat views of any other product.

Only the removal of the revisit interval reduced first-item AUC in every period. The reduction was statistically significant in the last two periods. In the final period, AUC fell by **0.04714** for first-item choice and **0.00227** for any cart addition. The ablation uses ordinary ROC AUC.

### Where the revisit interval enters the model

A longer revisit interval may reflect more intervening clicks or a shopper who was already browsing slowly. We fit two versions of each model on the same data splits. Both use the popularity of A, elapsed session time, views of A, the number of distinct other products, the maximum number of repeat views of any other product and `log(1 + P)`. Only `M1` receives `log(1 + T)`.

**Logistic regression** models the two outcomes separately and includes indicators for `k`. The **dual-task Transformer** tests whether the interval still helps when the model knows which products the shopper viewed and in what order. Its four attention heads connect the current view of A to earlier clicks. Both versions mask the time fields of individual clicks so the encoder cannot recover `T` from the gaps between them.

![A four-head Transformer encodes product views. A separate session summary supplies the revisit interval only to M1. The two branches feed predictions for any addition and for A first given an addition.](assets/figures/03-dual-task-transformer.png)

**Figure 3. Dual-task Transformer architecture and where the revisit interval enters the model.** Position 0 is the current view of A in Figure 1. The previous view of A is at position 2. Both versions receive the prior time of 465.8 seconds. The orange box shows where `M1` also receives the 53.7-second revisit interval.

Every session contributes to the loss for `p`. Only sessions with a cart addition contribute to the loss for `q`. The [training code](revisit/transformer.py) selects the epoch using joint log loss on the validation set. We average test scores across seeds `17`, `41` and `89`.

<details>
<summary>Model dimensions and training settings</summary>

- [Logistic regression](revisit/models.py) selects the L2 penalty from `0.1`, `1`, `10` and `100` using validation log loss. Counts of eight or more intervening clicks share one indicator.
- The sequence encoder combines product identity, within-session identity, position and the A indicator. A single Transformer layer uses 32 hidden dimensions, four attention heads and a 64-dimensional feed-forward layer. The 32-dimensional representation at the revisit joins a 24-dimensional summary.
- Training uses AdamW, a learning rate of `0.001`, batches of 256 and at most 22 epochs. We normalize each task’s training loss by the entropy of its training labels before averaging the two losses.

</details>

## Results

### AUC gains at the same number of intervening clicks

The [main AUC comparison](results/prediction/scores.csv) pairs positive and negative examples only when they have the same `k`. For first-item choice, a model ranks a pair correctly if it gives a higher score to the session in which A came first. Both versions already account for prior browsing pace.

![AUC gains for first-item choice exclude zero at Retailrocket and in both cosmetics months. All four intervals for any addition include zero.](assets/figures/04-auc-gains.png)

**Figure 4. AUC gains from adding the revisit interval to the dual-task Transformer.** Each point is the mean gain across three training runs. Horizontal lines show 95% confidence intervals from paired bootstrap resampling of visitors.

The Transformer’s first-item AUC improved significantly at Retailrocket and in both cosmetics months. For the occurrence of a cart addition, the AUC gains were close to zero in all four windows, and every 95% confidence interval included zero.

<details>
<summary>December cosmetics holdout · AUC for both models with and without the interval</summary>

| Model | Task | AUC without T | AUC with T | Gain [95% CI] |
| --- | --- | ---: | ---: | ---: |
| Logistic regression | Any addition | 0.55151 | 0.55150 | −0.00002 [−0.00483, 0.00491] |
| Logistic regression | A first, given an addition | 0.58299 | 0.62305 | +0.04006 [0.02450, 0.05589] |
| Transformer | Any addition | 0.54904 | 0.55129 | +0.00224 [−0.00101, 0.00551] |
| Transformer | A first, given an addition | 0.56686 | 0.59567 | +0.02881 [0.01983, 0.03787] |

In December, logistic regression achieved the higher first-item AUC. Even with product identities and browsing order available, the Transformer gained 0.02881 in first-item AUC when it received the interval. Gains are calculated before rounding.

</details>

### Which prediction benefits more from the revisit interval?

The two AUCs use different pairs of sessions. To compare the tasks on a common scale, we score the three mutually exclusive outcomes for every revisit using [joint log loss](revisit/metrics.py). The probabilities are `1 − p` for no addition, `p × q` for A first and `p × (1 − q)` for another item first.

Let `r` be the observed add-to-cart rate. Each loss reduction is the loss without `T` minus the loss with `T`. Multiplying the conditional first-item gain by `r` expresses it per revisit, including sessions with no addition.

$$
\Delta L_{\mathrm{joint}} = \Delta L_p + r\,\Delta L_q
$$

The table reports the **difference in contributions** per 1,000 revisits, $1{,}000 \times (r\,\Delta L_q - \Delta L_p)$. Positive values mean that first-item choice contributed more. We resampled visitors 5,000 times within each window, keeping all sessions from each sampled visitor together and scoring both model versions on each draw. Brackets show 95% confidence intervals.

| Test window | Revisits | With a cart addition | Logistic regression | Dual-task Transformer |
| --- | ---: | ---: | ---: | ---: |
| Retailrocket, Aug–Sep 2015 | 3,095 | 283 | 2.574 [0.888, 4.262] | 1.961 [0.574, 3.395] |
| Cosmetics, Nov 2019 | 9,522 | 2,440 | 1.718 [0.719, 2.699] | 0.872 [0.322, 1.429] |
| Cosmetics, Dec 2019 | 8,899 | 2,098 | 1.487 [0.457, 2.448] | 0.969 [0.392, 1.535] |
| Multi-category, Oct 2019 | 2,934 | 148 | 0.266 [−1.285, 1.679] | 0.716 [−0.351, 1.779] |

In the December cosmetics holdout, the Transformer’s average joint log loss fell from **0.68170 to 0.68037**, a relative reduction of about **0.19%**. Per 1,000 revisits, the contribution from first-item choice was 1.146 and the contribution from any cart addition was 0.177. Their difference was **0.969**. Most of this small improvement came from predicting which item shoppers added first.

## Behavioral interpretation

### How changes in first-item choice can offset each other

Among sessions with a cart addition, the shares of A and other products as first items must sum to one. To see whether the two choices offset each other in the overall add-to-cart rate, we include sessions with no cart addition. At revisit interval $t$, let $a(t)$ be the probability of adding A first and $b(t)$ the probability of adding another item first. The overall add-to-cart probability $c(t)$ and A’s share among first items $F(t)$ then satisfy

$$
c(t)=a(t)+b(t),\qquad F(t)=\frac{a(t)}{a(t)+b(t)}.
$$

![Fitted probabilities for A first, another item first and any cart addition across four test windows. In both cosmetics months the overall probability peaks before the probability of adding A first.](assets/figures/05-cart-probabilities.png)

**Figure 5. First-item and overall add-to-cart probabilities by revisit interval.** We fit the curves to all main-sample revisits in each window, adjusting for intervening clicks and prior browsing pace. Shading shows pointwise 95% confidence intervals. The horizontal axis spans roughly the 5th to 95th percentiles on a log scale. The vertical scale varies by site.

In both cosmetics months, the overall probability of a cart addition peaked before the probability of adding A first. Between the two peaks, the probability of adding another product first fell while the probability of adding A first continued to rise. **These changes partly offset each other in the total, yet both increased A’s share among first items.**

For example, in December the fitted add-to-cart probabilities at 20 and 60 seconds differed by only 0.22 percentage points. Among sessions with a cart addition, the estimated share with A first differed by 8.96 points.

| Fitted probability | 20 seconds | 60 seconds |
| --- | ---: | ---: |
| A first, across all revisits | 5.20% | 7.38% |
| Another item first, across all revisits | 19.79% | 17.39% |
| Any cart addition, across all revisits | 24.99% | 24.77% |
| A first, among sessions with a cart addition | 20.82% | 29.78% |

Across all pairs of observed revisit intervals in December, the average absolute differences for the two first-item probabilities summed to **4.74 percentage points**. For the overall add-to-cart probability, the average absolute difference was **1.73 points**. The share of variation that canceled was **63.6%** in December (95% CI [40.9%, 78.7%]) and **63.7%** in November [40.2%, 78.8%].

<details>
<summary>How closely did the two Transformer versions follow the cart records?</summary>

Within each test window, the paper fits a multinomial logistic regression to the three outcomes. It uses restricted cubic splines for the revisit interval and prior pace, and indicators for intervening clicks. To estimate the probability at 60 seconds, for example, it sets `T` to 60 for every revisit, retains each session’s actual `k` and `P`, and averages the fitted probabilities. The 20-second estimate uses the same sessions. Both points therefore represent the same mix of browsing histories.

![At the cosmetics store, the two models predict similar overall cart probabilities. M1 better captures how A’s share among first items rises with the revisit interval.](assets/figures/06-predicted-and-observed.png)

**Figure 6. Transformer predictions and fitted cart records at the cosmetics store.** The solid line and shaded band show the fit to cart records and its pointwise 95% confidence interval. The dashed and dash-dotted lines show fits to the predictions of `M0` and `M1`, averaged over three seeds.

The two versions produced similar curves for any cart addition. For first-item choice, `M0` underestimated the rise in A’s share as intervals lengthened. The estimates from `M1` were lower at shorter intervals and higher at longer ones, closer to the pattern in cart records.

For every pair of observed intervals, we compared the difference in predicted probabilities with the difference fitted from cart records. For A’s share among first items, adding `T` reduced mean absolute error by **2.099 percentage points** in November and **2.175** in December. For any cart addition, both confidence intervals for the error reduction included zero.

</details>

### Does the model use the changes that cancel out?

We compared `M0` and `M1` within each session. Suppose adding the interval raises the probability of A first by 3 percentage points and lowers the probability of another item first by 2 points. Only 1 point remains in the overall cart probability. We undo the matching 2 points on both sides, keeping that 1-point increase intact.

In the December cosmetics test, [undoing these offsetting adjustments](results/prediction/redistribution.csv) raised the Transformer’s joint log loss by **0.721 per 1,000 revisits** (95% CI [0.366, 1.070]). Loss also rose by 0.884 at Retailrocket and 0.680 in the November cosmetics test. Because each session’s predicted probability of any cart addition stayed fixed, the entire increase came from less accurate first-item predictions.

### Which findings hold up?

- **Broader sample.** When we omitted the prior-pace requirement and used all 46,524 eligible test revisits, the Transformer’s first-item AUC gain remained positive with a 95% interval above zero at Retailrocket and in both cosmetics months.
- **Nonlinear timing.** Allowing [logistic regression to fit a curve](results/spline/joint_loss.csv) preserved the larger contribution for first-item choice in both cosmetics months. At Retailrocket the interval for the difference included zero.
- **Returning after viewing another product.** The paper also excludes immediate repeats such as `A → A`. In the December cosmetics data, first-item AUC still rose by 0.01890 [0.00665, 0.03032], but the contribution difference was 0.576 [−0.167, 1.315] per 1,000 revisits. Ranking improved, while the relative contributions became harder to distinguish.

### Implications for product pages

Shoppers with similar predicted cart probabilities may favor different products. A retailer could test whether to highlight the revisited item’s options or offer a comparison with recently viewed alternatives. Such a test should track the overall add-to-cart rate and both first-item outcomes. A shift from one product to another can leave the number of sessions with a cart addition unchanged.

The relationship varies across sites. A longer interval may reflect product comparison or time away from the page. Click logs alone cannot distinguish these activities.

## Reproducibility

### What this release covers

| Analysis | Files |
| --- | --- |
| Retailrocket feature ablations over four test periods | [AUC and log loss](results/ablation.csv) |
| Prediction with and without the revisit interval | [Task scores](results/prediction/scores.csv) · [Joint loss](results/prediction/joint_loss.csv) · [Individual seeds](results/prediction/by_seed.csv) |
| Nonlinear timing effects in logistic regression | [Spline comparisons](results/spline/) |
| Supplementary comparisons across four revisit-interval groups | [Group rates](results/behavior/rates.csv) · [Observed and predicted rates](results/behavior/observed_and_predicted.csv) |

In the prediction tables, `condition = pace` selects the main analysis and `condition = steps` selects the broader sample. Figure 4 uses the [task scores](results/prediction/scores.csv) for the main analysis. The [four-group comparison](results/behavior/samples.csv) retains 24,113 revisits in strata represented in all four groups. Figure 5 uses all 24,450 main-sample revisits, and Figure 6 focuses on the cosmetics store. This release includes the figures from the paper. The separate scripts for fitting the continuous curves and scoring December subgroups are outside the release.

### Run the tests

The study used CPython 3.9 on a CPU. Run these commands in a POSIX shell with Git, Make and Python 3.9 installed. The tests use synthetic examples and the included reference tables, so they run without the raw clickstreams.

```sh
git clone https://github.com/1Zhouzijie/product-revisit-and-cart-choice.git
cd product-revisit-and-cart-choice
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
make test
```

<details>
<summary>Read the December contribution difference directly from the CSV with Python</summary>

Run this from the repository root. The [joint-loss table](results/prediction/joint_loss.csv) stores values per revisit and retains the original site labels. The example selects the December cosmetics holdout and reports the estimate and both confidence limits per 1,000 revisits using only the Python standard library.

```sh
python3 - <<'PY'
import csv

with open("results/prediction/joint_loss.csv", encoding="utf-8") as f:
    row = next(
        r for r in csv.DictReader(f)
        if r["condition"] == "pace"
        and r["site"] == "美妆12月"
        and r["model"].startswith("Transformer")
    )

keys = ("choice_minus_any", "choice_minus_any_lo95", "choice_minus_any_hi95")
gap, low, high = (1000 * float(row[key]) for key in keys)
print(f"{gap:.3f} [{low:.3f}, {high:.3f}]")
PY
```

Expected output is `0.969 [0.392, 1.535]`.

</details>

### Rebuild the reference tables

To regenerate the reference tables, download the five original archives and keep them compressed. [The data manifest](data/sources.json) lists the source URLs, expected paths and SHA-256 checksums.

| Source | Local path |
| --- | --- |
| [Retailrocket](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset) | `data/raw/retailrocket.zip` |
| REES46 cosmetics · [Oct](https://data.rees46.com/datasets/cosmetics/2019-Oct.csv.gz) · [Nov](https://data.rees46.com/datasets/cosmetics/2019-Nov.csv.gz) · [Dec](https://data.rees46.com/datasets/cosmetics/2019-Dec.csv.gz) | `data/raw/cosmetics/` with the three original filenames |
| REES46 multi-category · [Oct](https://data.rees46.com/datasets/marketplace/2019-Oct.csv.gz) | `data/raw/marketplace/2019-Oct.csv.gz` |

```sh
make reproduce
```

The [Makefile](Makefile) runs the tests, verifies the input checksums, prepares the samples, fits the models and runs 5,000 bootstrap draws. It then compares **17 CSV files** in `work/results/` with the [reference tables](results/). Session records and individual predictions stay in `work/`.

To run the stages separately, use `make prepare`, `make train`, `make score` and `make verify` in that order. For a quick check after training, `make score DRAWS=100` uses fewer resamples. Run `make score` again with the default 5,000 draws before comparing confidence intervals.
