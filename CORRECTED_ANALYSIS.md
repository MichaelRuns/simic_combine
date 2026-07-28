# Corrected Analysis – Hypothyroid Kitten T4 Dosing

## 1. Data Review

- Raw CSV: 344 rows (including 2 header/meta rows).
- After dropping reference-range row and filtering T4>0, valid Weight & Control: **229 treatment observations**.
- Animal IDs: raw 38 unique before cleaning (includes variant names like “Bauhaus(Waldorf)”, “Misty OKP”, “Stratus aka Figaro”, plus trailing spaces “January ”, “Oriole ” and placeholder “# first visits”). After normalization: **34 animals**.
- Controlled visits (Status 1 = normal TT4, normal TSH): **97 observations across 27 animals**.
- Weight distribution: 0.32–6.8 kg. Critical gap:
  - 0–1 kg: 18 observations, **0 controlled** (0% rate)
  - 1–2 kg: 35 obs, 11 controlled (31%)
  - 2–3 kg: 40 obs, 19 controlled (47%)
  - 3–4 kg: 36 obs, 26 controlled (72%)
  - 4–5 kg: 61 obs, 28 controlled (46%)
  - 5–7 kg: 39 obs, 13 controlled (33%)
- Dose values are quantized to tablet sizes: 12.5, 25, 37.5, 50, 75, 100, 125, 150, 200 mcg single dose; Frequency 1 or 2 → daily dose = T4*Freq.
- “Dosage T4” column in CSV = single dose per kg (T4/Weight), not daily dose per kg. Our `dose_per_kg = T4*Freq/Weight` = “Dosage T4” * Freq.

**Biological signal:**
- Light kittens (<2 kg): controlled median 100 mcg/kg vs undertreated 82 mcg/kg → undertreated received less per-kg.
- Heavy kittens (≥3 kg): controlled 36, undertreated 27, overtreated 45 mcg/kg → dosing matters.
- Correlation (controlled): Weight vs daily_dose r=0.12 (NS), Weight vs dose_per_kg r=–0.67 (strong negative). Total dose near-flat, per-kg declines as ~1/Weight → median total dose ~150–160 mcg constant across bins.

## 2. Review of Original Analysis – Errors

### Claims
- Original: Dose = 142×W^0.14, R²=0.017, n=97 controlled
- Mixed: Dose = 94×W^0.40 controlled, n=229 across 34 animals, ICC=0.478, marginal R²=0.241

### Corroborated
- Smaller kittens need higher mcg/kg (supported by binned medians and negative correlation).
- Individual variation large (ICC 0.48–0.56).

### Errors Disproved / Qualified

1. **Pseudoreplication** – Treating 97 controlled visits as independent inflates n. True independent n is 27 animals. Within-animal log-log slope (controlled) mean –0.30 median –0.06, many slopes ≈0 (dose kept constant as kitten grows). Mixed model controlled-only: b=–0.025, p=0.79.

2. **Selection bias & extrapolation** – 0–1 kg has 0% control. Model predicts at 1.0 kg with no data. Table starting at 1.0 kg is extrapolation; minimum controlled weight is 1.245 kg.

3. **R² misuse** – R²=0.017 on raw scale via `curve_fit` assumes additive errors; doses are multiplicative/quantized. Log-scale OLS: controlled all-obs slope 0.065, R²_log=0.003, p=0.605 (NS). Original exponent 0.14 has SE 0.11 → CI includes 0. Reporting R² without p hides non-significance.

4. **Post-treatment bias in mixed model** – Model `log(dose) ~ log(weight) + is_controlled + (1|Animal)` includes outcome `is_controlled` as predictor. This biases weight effect. Correct model restricts to controlled only or models P(control).

5. **Within vs between confounding** – All-data per-animal mean gives b=0.983 (R²=0.64, p≈10⁻⁹) → clinical practice doses linearly (~46 mcg/kg constant). Controlled per-animal median gives b=0.167 NS. Single coefficient in mixed all-data model (b=0.40) averages these conflicting within (flat) and between (linear) effects.

6. **Dosage column misinterpretation** – “Dosage T4” is not daily dose/kg. Documentation must clarify.

7. **Animal ID cleaning** – First column header is `Unnamed: 0`, not `Animal ID`. Code that checks `"Animal ID" in df.columns` then falls back to `df.columns[0]` works, but tests that assert `Animal ID` column would fail. Trailing spaces need strip.

### Logistic check (additional)
- logit(P_controlled) ~ dose_per_kg + weight + interaction: interaction p=0.011, dose_x_weight coef +0.0089 → optimal dose depends on weight, supporting allometry but not captured by simple power law.

## 3. Corrected Model

### Recommended: First-controlled per animal (avoids pseudoreplication)
- Method: For each of 27 animals that achieved control, earliest age controlled visit = optimal dose that first worked. One independent point per animal. Fit log-log OLS: log(Dose)=log(a)+b·log(W).
- Result: **Dose = 123.7 × W^0.35**, per-kg = 123.7×W^-0.65
  - n=27, R²_log=0.167, p=0.034 (significant), b CI [0.03,0.67]
  - Compare original b=0.14 CI [–0.08,0.36] NS, first-controlled b=0.35 significant.

### Variance decomposition: Mixed controlled-only
- log(Dose)=log(a)+b·log(W)+(1|Animal), only controlled
- b=–0.025±0.09 p=0.79 NS, ICC=0.56 → after accounting for animal, weight within animal explains nothing (dose kept constant as kitten grows). Between-animal SD 0.38 log units → 46% typical animal-to-animal variation at same weight.

### Empirical pragmatic table (primary clinical guide, given low R²)
- 1–2 kg: 100 mcg/kg (total ~161)
- 2–3 kg: 69 mcg/kg (~164)
- 3–4 kg: 47 mcg/kg (~155)
- 4–5 kg: 36 mcg/kg (~150)
- 5–7 kg: 30 mcg/kg (~165)
- Median total ~150–160 mcg essentially constant; per-kg declines sharply. Linear dosing at 46 mcg/kg constant (current practice) underdoses <2 kg.

### Recommended dosing rule (corrected model) for web calculator
- At 1 kg: 124 mcg/day (124 mcg/kg)
- 1.5 kg: 142 (95)
- 2 kg: 157 (79)
- 3 kg: 181 (60)
- 4 kg: 200 (50)
- 5 kg: 216 (43)
- 6 kg: 230 (38)

Use with warning: <1 kg no data – start ≥100 mcg/kg and monitor; individual variation large – recheck TT4/TSH.

## 4. Artifacts

- Figures 9–13 (corrected): `figures/fig9_control_rate_by_weight.png`, `fig10_binned_medians.png`, `fig11_first_controlled_regression.png`, `fig12_corrected_comparison.png`, `fig13_individual_variability.png` (plus PDF).
- Interactive: `figures/interactive_dose_vs_weight.html` and `docs/interactive.html` – now includes corrected curve, original, mixed, binned medians.
- Web app: `docs/index.html` – static, no server, explains biology, errors, corrected model, includes calculator. Images copied to `docs/figures/`. Data JSON exported `docs/binned_stats.json`.
- CLI: `python -m simic_combine.predict` now prints original, mixed, and corrected models.
- Code: new functions `get_first_controlled_per_animal`, `get_binned_control_stats`, `fit_first_controlled_model`, `fit_mixed_model_controlled_only`, `CorrectedAllometricModel`.

## 5. Validation

- Tests: `pytest tests/` 28 passed.
- Figures regenerated with `generate_all_figures(show=False)`.
- GitHub Pages: `docs/index.html` uses only static assets under `docs/`, calculator pure JS.

## 6. Limitations & Next Steps

- No controlled data <1 kg → need prospective trial with higher per-kg dosing.
- R²_log only 0.17 → weight explains minority; need hierarchical Bayes with age, lab, T3.
- Pill quantization prevents precise allometric titration.
- Probability-of-control modeling (logistic with dose×weight interaction p=0.011) may be better than dose-vs-weight regression among successes only.

