# Report: is there temporal drift in this credit-scoring baseline?

**Setup.** Lending Club application-time features, 1.35 M resolved loans. Train 2012-01…2014-12 (411 k rows, default rate 17.2 %); test 2015-01…2018-12 (894 k rows, 21.5 %). LogReg and LightGBM, quarterly AUC with 95 % bootstrap CI. Code: `make baseline`. Figures: `reports/figures/`.

## 1. Is drift visible, and how much?

**Short answer: with real data, no material drift. AUC is flat, and the apparent calibration drift from 2016Q2 is label censoring (section 1b). The workshop's drift demo therefore uses clearly-labeled synthetic drift (section 4).**

| | LogReg | LightGBM |
|---|---|---|
| In-period holdout AUC (train window, 80/20) | 0.652 | 0.655 |
| Random split over all years | 0.662 | 0.671 |
| Temporal test, all of 2015–2018 | 0.663 | 0.664 |
| Quarterly AUC range, 2015Q1–2018Q3 | 0.655–0.673 | 0.656–0.671 |

- AUC is flat at about 0.66 for 15 quarters, with no downward trend. The "notebook number" (random split) overstates temporal performance by only about 0.007 for LightGBM and not at all for LogReg. **The textbook story "random split inflates AUC, temporal split reveals decay" does not hold on this data.**
- 2018Q4 AUC collapses to 0.54–0.57 (n = 5 k). This is an artifact, not drift: its observed default rate is 2.4 %, because only loans that resolved before the data cut-off are present.
- The calibration gap seen from 2016Q2 in the Zenodo extract (observed/expected 1.36–1.51) turned out to be label censoring, not drift (section 1b). The 2018Q3/Q4 ratios (0.68, 0.17) are censoring too.

Absolute performance is also modest (AUC about 0.66). This is expected: the dataset removes Lending Club's grade, sub-grade and interest rate, which are not application-time inputs.

### 1b. Label censoring (original Kaggle file, `make censoring`)

The Zenodo extract keeps only `Fully Paid` / `Charged Off`. Loans still `Current` at the snapshot (data cut-off 2019-03, from the max `last_pymnt_d`) are dropped, so for recent cohorts the surviving labels over-represent early defaults. Evidence, 36-month loans only (`reports/censoring_36m.csv`, `reports/figures/censoring_36m.png`):

| issue quarter | share with a final outcome | observed default | mean predicted | obs/exp | AUC |
|---|---|---|---|---|---|
| 2015Q1–Q4 | 100 % | 14.6–15.4 % | 13.5–14.0 % | 1.06–1.11 | 0.638–0.648 |
| 2016Q1 | 93 % | 16.1 % | 13.5 % | 1.19 | 0.652 |
| 2016Q2 | **68 %** | **22.4 %** | 13.7 % | **1.63** | 0.653 |
| 2017Q1 | 51 % | 20.1 % | 13.2 % | 1.53 | 0.659 |
| 2018Q4 | 4 % | 2.6 % | 11.3 % | 0.23 | 0.584 |

The jump coincides with `issue + 36 months` crossing the data cut-off, the 60-month default rate is flat (about 33–37 %), and the share of resolved loans collapses at the same point. This is strong circumstantial evidence, not a proof: I have no snapshot date column other than `last_pymnt_d`.

**Clean evaluation (36-month loans, cohorts matured with a 3-month margin, train 2012–2014, test 2015, n = 283 k): AUC 0.644, observed/expected 1.09.** The model slightly under-predicts 2015, but there is no degradation. Note the clean window is only 12 months; the real data do not support a longer drift-free temporal test. Pooling both terms is not possible without bias because 60-month loans mature before 2014-03 only.

Teaching point: a "silent failure" can be produced by the *evaluation data*, not the model. A monitoring dashboard built on resolved loans would have raised a false drift alarm in 2016Q2.

## 2. Which features shift most (PSI vs. training window, Zenodo extract)

PSI: 10 reference-quantile bins for numeric features (NaN as its own bin), category shares for categorical ones. Rule of thumb: < 0.1 stable, 0.1–0.25 moderate, > 0.25 major.

| feature | all test | 2015 | 2016 | 2017 | 2018 |
|---|---|---|---|---|---|
| addr_state | 0.040 | 0.020 | 0.059 | 0.066 | 0.066 |
| dti_n | 0.027 | 0.035 | 0.027 | 0.019 | 0.052 |
| purpose | 0.025 | 0.014 | 0.030 | 0.061 | 0.116 |
| zip3 | 0.024 | 0.014 | 0.037 | 0.046 | 0.063 |
| emp_length_yrs | 0.018 | 0.011 | 0.021 | 0.037 | 0.042 |
| revenue | 0.015 | 0.003 | 0.016 | 0.048 | 0.085 |
| loan_amnt | 0.014 | 0.003 | 0.014 | 0.045 | 0.085 |
| fico_n | 0.009 | 0.005 | 0.006 | 0.031 | 0.172 |
| home_ownership_n | 0.008 | 0.005 | 0.010 | 0.011 | 0.021 |
| experience_c | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

No feature exceeds 0.1 over the full test window. Only 2018 crosses it (fico_n 0.17, purpose 0.12), and 2018 is the censored year, so that may be a resolved-loan selection effect. **Covariate drift is small here; the drift that exists is in P(y | x) / base rate, which PSI on inputs cannot see.** That is itself a useful workshop point.

## 3. Features to submit to compliance review

This is educational triage for a compliance reviewer, **not legal advice** and not a legal conclusion. The dataset contains **no direct protected attributes** (no race, sex, age, ethnicity), so disparate impact cannot be measured here without an imputation method such as BISG, which I did not apply.

| feature | why review | evidence in this repo |
|---|---|---|
| `zip_code` / `zip3` | Classic redlining proxy for race / national origin; very high cardinality, so it can encode neighborhood identity | Used in baseline |
| `addr_state` | Coarser geographic proxy | Highest PSI of any feature (0.040) |
| `emp_length` | Can proxy for age | Used in baseline |
| `home_ownership_n` | Wealth/age/family-status proxy | Used in baseline |
| `revenue` (stated income) | Self-reported, can correlate with sex/age; income-source rules vary by regime | Used in baseline |
| `title`, `desc` (free text) | Can leak protected or sensitive information and arbitrary proxies | **Excluded** from baseline; would need review before any use |

**Cost of dropping geography is near zero.** Removing `addr_state` + `zip3` changes overall temporal AUC from 0.6633 → 0.6603 (LogReg) and 0.6638 → 0.6643 (LightGBM). If the lift is within noise, the compliance risk is not buying anything. This is a clean workshop demonstration of "remove first, then justify".

## 4. Synthetic drift demo (`make synthetic`) — SYNTHETIC, not a finding

Because real data show no drift, I inject drift into the clean 2015 window and leave the model untrained on it. Ramp: 0 in 2015-04, 1 in 2015-12.

- **Covariate (synthetic):** stated income −15 %, DTI +4 points.
- **Concept (synthetic):** up to 20 % of non-defaults among borrowers with FICO above the training 75th percentile are flipped to defaults. FICO's distribution does not change.

| month | AUC real | AUC synthetic | obs/exp real | obs/exp synthetic |
|---|---|---|---|---|
| 2015-01 | 0.647 | 0.647 | 1.06 | 1.06 |
| 2015-08 | 0.648 | 0.589 | 1.05 | 1.14 |
| 2015-12 | 0.645 | 0.549 | 1.15 | 1.29 |

PSI in 2015Q4 vs. train (`reports/synthetic_psi.csv`): `dti_n` 0.03 → **0.31**, `revenue` 0.01 → 0.04, **`fico_n` 0.004 → 0.004**. PSI catches the covariate drift, partly (income barely registers), and is blind to the concept drift that does most of the AUC damage. That is the demonstration: input monitoring is necessary and not sufficient; you need outcome-based monitoring, with labels that arrive late, which is exactly why section 1b matters.

The constants are arbitrary, chosen to be visible but not cartoonish. Figure: `reports/figures/synthetic_drift.png`.

## 5. Compliance exercise with SYNTHETIC protected attributes (`make compliance`)

Educational screening, **not legal advice**. The data contain no protected attributes, so I fabricated two (`synthetic_protected.py`, all columns `synth_*`, group labels G1/G2 map to no real category). Construction: ZIP prefixes carry a clustered latent share of G2, and higher income lowers the odds of G2 (−0.5 logit per SD); synthetic age is 22 + 3 × years of employment + noise. Real default labels are untouched, so **group has no causal effect on default by construction**. Any disparity comes from proxies. The strengths (`GROUP_BETA`, `INCOME_LOGIT_PER_SD`) are my arbitrary choices, so these numbers show the method, not a real-world magnitude.

Setup: LightGBM, train 2012–2014, test 2015 (36-month matured loans, n = 283 k), approve the 70 % lowest-risk applicants. `reports/compliance_synthetic.csv`, `reports/figures/compliance_synthetic.png`.

| features used | AUC | reconstruct G2 (AUC) | reconstruct age 62+ (AUC) | approval ratio G2/G1 | approval ratio 62+/<62 |
|---|---|---|---|---|---|
| all | 0.644 | **0.80** | **0.90** | 0.92 | 1.13 |
| − geography | 0.647 | 0.59 | 0.90 | 0.92 | 1.15 |
| − geography − emp. length − home ownership | 0.638 | 0.59 | 0.59 | 0.91 | 1.08 |

`zip3` alone reconstructs G2 with AUC 0.79. Calibration is similar across groups (obs/exp 1.08 for G2, 1.09 for G1); AUC is 0.635 for G2 vs 0.647 for G1.

What this teaches:
1. **"Fairness through unawareness" fails the proxy test.** Without the protected attribute the model's features still reconstruct it (0.80 for group, 0.90 for age).
2. **Proxy leakage is not the same as adverse impact.** Geography is a strong proxy yet dropping it leaves the approval ratio at 0.92 and the AUC unchanged (+0.003), because ZIP carries almost no default signal here. The remaining disparity (0.92, above the 0.80 screening line) flows through income, a legitimate underwriting factor that correlates with group by construction.
3. **The direction of a proxy matters.** Employment length proxies age, but it *favors* 62+ applicants (ratio 1.13), since longer tenure signals lower risk. Dropping it lowers that ratio to 1.08 and costs 0.009 AUC.
4. Dropping geography is nearly free and removes the most reconstructable proxy; dropping tenure and home ownership too costs accuracy for little fairness gain. A reviewer would likely recommend the first and ask for justification on the second.

With these parameters no variant crosses the 0.80 line. Raising `INCOME_LOGIT_PER_SD` or making group predictive of default would create a violation; I left the defaults rather than tune toward a dramatic result; students move them via `--income-logit` / `--zip-beta` (`docs/EXERCISE_compliance.md`). With `--income-logit -2.0` the G2 approval ratio drops to 0.76, and dropping geography does not repair it (0.74), since the disparity then flows through income.

## 6. Other options not taken
Freddie Mac (registration; terms forbid redistribution) or a longer train/test gap, e.g. 2009–2011 vs. 2015, could show real regime change; not run.
