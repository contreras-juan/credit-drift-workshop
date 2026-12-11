# Lab: auditing a credit model for proxy discrimination (SYNTHETIC attributes)

> Educational exercise, **not legal advice**. The protected attributes (`synth_group` G1/G2, `synth_age`) are **fabricated**
> and map to no real demographic category. See `src/beyond_the_notebook/synthetic_protected.py`.
> The 0.80 line is a screening rule of thumb, not a legal threshold for credit.

Run the baseline audit: `make compliance`. Output: `reports/compliance_synthetic.csv` and `reports/figures/compliance_synthetic.png`.

## Questions
1. **Proxy test.** With the protected attribute removed from the features, can it still be reconstructed? Which features carry it? (`proxy_auc_*`, `zip3_only_proxy_auc_group`)
2. **Outcome test.** Does any variant fall below 0.80 on the approval ratio (`air_group`, `air_age62`)? With the defaults, none does.
3. **Turn the knob.** Make the synthetic group more tied to income:
   `uv run python -m beyond_the_notebook.compliance --income-logit -2.0 --tag strong`
   Where does `air_group` cross 0.80? Try -1.0, -1.5, -2.0, -3.0.
4. **Remove, then justify.** Dropping geography no longer fixes the ratio at the strong setting. Why? (Hint: which feature carries the signal now, and is it legitimate?)
5. **Cost.** What does each removal cost in AUC (`auc`) and in per-group accuracy (`auc_G1` vs `auc_G2`)?
6. **Cluster the ZIPs.** Try `--zip-beta 0.3 0.7` (more clustered). Does the geography proxy get stronger? Does the outcome change?
7. **Argue it.** For one variant, write three sentences a compliance reviewer would accept: what you removed, what you kept, and the evidence.

## Instructor notes
- The notebook lab (`solutions/04_compliance_audit.ipynb`, Zenodo data, 100 k training sample) gives different numbers from the CLI run: defaults `air_group` ≈ 0.96 (full) / 0.95 (no geo); `INCOME_LOGIT=-2.0` alone ≈ 0.86 / 0.84, which does **not** cross 0.80; adding `APPROVE_SHARE=0.5` gives ≈ 0.76 / 0.74.
- CLI reference points (original file, test = 2015, 36-month matured loans): defaults give `air_group` ≈ 0.92 for all variants; `--income-logit -2.0` gives ≈ 0.76 (full), 0.74 (no geo), 0.74 (no geo, tenure, home ownership).
- The point of Q4: once the disparity flows through a legitimate underwriting feature (income), removing the obvious proxy (ZIP) lowers *leakage* but not *impact*. That needs a policy decision, not a feature-drop.
- Real default labels are untouched; group has no causal effect on default by construction.
