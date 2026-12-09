# Live Weight Estimation of Suri Alpacas — Multiple Regression

Model to estimate the **live weight** of Suri alpacas from 15 body measurements
(data from CIP La Raya, Universidad Nacional del Altiplano, 2019), searching for the most parsimonious model.

## Methods
- Exploratory analysis and correlation matrix.
- Variable selection: stepwise (AIC), all-subsets and best-subsets (`olsrr`, `leaps`).
- Full assumption diagnostics: normality (Shapiro-Wilk, Lilliefors, Anderson-Darling, Jarque-Bera),
  homoscedasticity (Breusch-Pagan), independence (Durbin-Watson, runs test), multicollinearity (VIF), partial regression plots.

## Contents
| File | Description |
|---|---|
| `regresion_multiple_2026.R` | Full analysis in R |
| `REGRESION_LINEAL_MULTIPLE_alpacas.ipynb` | Same analysis in Python |
| `python/analisis_alpacas_suri.py` | Python script with stepwise selection and figures |
| `alpaca_suri.csv` / `.xlsx` | Data |
| `trabajo.pdf` | Report |

## Stack
R · Python · statsmodels · scikit-learn

---
*Code comments, notebooks and reports are in Spanish. Spanish documentation: [README.es.md](README.es.md).*
