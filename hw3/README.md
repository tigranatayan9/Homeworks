# Homework 3: Survival analysis and customer lifetime value

What drives churn among 1,000 telecom subscribers, and what are they worth? This homework fits accelerated
failure time (AFT) models with every distribution lifelines offers (plus Exponential and Generalized Gamma),
picks one, keeps its significant variables, and uses it to compute a CLV for every customer and an annual
retention budget.

**Start with [`survival_analysis.ipynb`](survival_analysis.ipynb).** It holds the code, the results and the
report (Section 10).

## How to run

```bash
pip install -r requirements.txt
jupyter notebook survival_analysis.ipynb
# or re-run it from the command line, about 30 s:
jupyter nbconvert --to notebook --execute --inplace survival_analysis.ipynb
```

## Files

| File | Contents |
|---|---|
| `survival_analysis.ipynb` | Analysis and report, saved with its outputs |
| `survival_clv.py` | Helpers: encoding, the five AFT models (with a custom Exponential AFT fitter), model comparison, backward elimination with likelihood-ratio tests, CLV, figures |
| `data/telco.csv` | The dataset |
| `output/` | Figures, tables (`clv_per_customer.csv`, `retention_targets.csv`, model comparisons, CLV by segment) and the final model (`final_model.pkl`), all written by the notebook |
| `Homework-3-Survival-Analysis.pdf` | The assignment |

## Results

| Model (all 12 variables) | AIC | ΔAIC | Concordance |
|---|---:|---:|---:|
| **LogNormal** | 2954.0 | 0.0 | 0.787 |
| Generalized Gamma | 2955.0 | 0.9 | 0.787 |
| LogLogistic | 2956.2 | 2.2 | 0.787 |
| Weibull | 2964.3 | 10.3 | 0.784 |
| Exponential | 2973.2 | 19.2 | 0.784 |

![Average survival curve of every model against Kaplan-Meier](output/survival_curves_all_models.png)

- **Final model: LogNormal AFT.** It has the best AIC and BIC and the closest fit to Kaplan-Meier, and Generalized
  Gamma does not improve on it (LR test p = 0.30). Its risk pattern is plausible: highest in the first two years,
  falling after. The same six variables are significant under every distribution: internet, package (custcat),
  age, years at address, marital status and voice.
- **Churn drivers, as time ratios** (multipliers on expected lifetime): internet ×0.43, voice ×0.63; E-service
  ×2.79, Total ×2.75 and Plus ×2.28 vs. Basic for the same services; married ×1.56; +10 years of age ×1.45; +10
  years at the same address ×1.53.
- **CLV per customer** averages \$1,237 (range \$261–\$1,632). The most valuable segments are settled long-stayers
  (age 50+, 10+ years at the address: \$1,540 each, 28% of total CLV) and Plus or E-service subscribers without
  internet (\$1,436 each, 42% of total CLV).
- **Annual retention budget: ≈ \$79k** (≈ \$109 per active subscriber). The model expects 71 of the 726 active
  subscribers to churn within 12 months, and that is the remaining CLV they would take with them. A Kaplan-Meier
  benchmark gives ≈ \$64k.

## Assumptions

The data has no revenue column, so CLV assumes a **\$30 monthly margin** per subscriber. Money is discounted at
**10% a year**, applied monthly, as in the slides, over a **72-month horizon**, the longest tenure in the data.
Every dollar figure scales linearly with the margin.
