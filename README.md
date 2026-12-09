# Estimación del peso vivo de alpacas Suri con regresión múltiple

Modelo para estimar el **peso vivo** de alpacas de raza Suri a partir de 15 medidas biométricas
(datos del CIP La Raya, UNA-Puno, 2019), buscando el modelo más parsimonioso.

## Método
- Análisis exploratorio y matriz de correlaciones.
- Selección de variables: *stepwise* (AIC), todos los subconjuntos y mejores subconjuntos (`olsrr`, `leaps`).
- Diagnóstico completo de supuestos: normalidad (Shapiro, Lilliefors, Anderson-Darling, Jarque-Bera),
  homocedasticidad (Breusch-Pagan), independencia (Durbin-Watson, rachas), multicolinealidad (VIF) y gráficos de regresión parcial.

## Contenido
| Archivo | Descripción |
|---|---|
| `regresion_multiple_2026.R` | Análisis completo en R |
| `REGRESION_LINEAL_MULTIPLE_alpacas.ipynb` | Mismo análisis en Python (notebook) |
| `python/analisis_alpacas_suri.py` | Script Python con stepwise y figuras (`python/fig*.png`) |
| `alpaca_suri.csv` / `.xlsx` | Datos |
| `trabajo.pdf` | Informe |

## Ejecutar
```bash
pip install -r requirements.txt
cd python && python analisis_alpacas_suri.py
```
En R: abrir `regresion_multiple_2026.R` en RStudio (paquetes: tidyverse, car, lmtest, olsrr, leaps, MASS, psych, corrplot, nortest, moments, lawstat, performance).

**Stack:** R · Python · statsmodels · scikit-learn
