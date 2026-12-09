# ==============================================================================
# 1. CARGA DE LIBRERÍAS (Organizadas y sin duplicados)
# ==============================================================================
# Manipulación y gráficos
library(tidyverse)   # Incluye dplyr, ggplot2 y purrr
library(ggpubr)

# Análisis Estadístico y Diagnósticos
library(psych)       # describe()
library(car)         # scatterplotMatrix, crPlots, ncvTest, vif, durbinWatsonTest
library(lmtest)      # bptest()
library(nortest)     # lillie.test, ad.test
library(moments)     # jarque.test
library(lawstat)     # runs.test

# Selección de Modelos y Reportes
library(MASS)        # stepAIC
library(leaps)       # regsubsets
library(olsrr)       # ols_step_all_possible, ols_step_best_subset
library(corrplot)    # Mapas de correlación
library(performance) # r2(), check_model() opcional
library(forestmodel) # forest_model()

# ==============================================================================
# 2. CARGA Y EXPLORACIÓN DE DATOS
# ==============================================================================
# Se evita 'attach()' ya que puede duplicar variables en memoria y causar errores
data1 <- read.table("alpaca_suri.txt", header = TRUE)
glimpse(data1)
psych::describe(data1)

# Gráfico de dispersión inicial con ggplot2
ggplot(data = data1, aes(x = PTOR, y = PEVI)) +
  geom_point(alpha = 0.7, color = "darkgreen") +
  geom_smooth(method = "lm", se = FALSE, color = "blue") +
  theme_pubr() +
  labs(
    title = "Figura 1. Medidas zoométricas de alpaca",
    x = "Perímetro de Tórax (cm)", 
    y = "Peso Vivo (kg)"
  )

# ==============================================================================
# 3. REGRESIÓN LINEAL SIMPLE Y ANÁLISIS DE VARIANZA (ANOVA)
# ==============================================================================
model_simple <- lm(PEVI ~ PTOR, data = data1)
summary(model_simple)
confint(model_simple)

# Tabla ANOVA automatizada (reemplaza el cálculo matricial manual propenso a errores)
tabla_anova_simple <- anova(model_simple)
print(tabla_anova_simple)

# Coeficiente de Determinación (R2) en porcentaje
r2_simple <- summary(model_simple)$r.squared * 100
cat("R2 del modelo simple:", round(r2_simple, 2), "%\n")

# ==============================================================================
# 4. ANÁLISIS DE CORRELACIONES MÚLTIPLES
# ==============================================================================
# Matriz de correlación de todas las variables numéricas
matriz_cor <- cor(data1)

# Gráficos de correlación optimizados
par(mfrow = c(1, 1))
corrplot::corrplot.mixed(matriz_cor, lower = "circle", upper = "number", order = "hclust")

# Visualización de dispersión múltiple (car)
car::scatterplotMatrix(~ PEVI + ALZA + AGRU + ACBZ + LCUE + AMPL + PROF + 
                         LDOR + PTOR + LCRA + LACA + ACAR + LCAR + CUEL + PCUE + ACUE, 
                       data = data1, spread = FALSE, smoother.args = list(lty = 2))

# ==============================================================================
# 5. REGRESIÓN LINEAL MÚLTIPLE Y SELECCIÓN DE MODELOS
# ==============================================================================
# Modelo con todas las variables explicativas
model_full <- lm(PEVI ~ ., data = data1)
summary(model_full)

# Diagnóstico de multicolinealidad inicial
cat("VIF del modelo completo:\n")
car::vif(model_full)

# --- Métodos de Selección de Variables ---

# A. Stepwise AIC (Ambos sentidos)
model_stepwise <- MASS::stepAIC(model_full, direction = "both", trace = FALSE)
summary(model_stepwise)

# B. Búsqueda exhaustiva (regsubsets)
subset_models <- leaps::regsubsets(PEVI ~ ., data = data1, nbest = 2)
par(mfrow = c(1, 2))
plot(subset_models, scale = "Cp", col = "blue")
plot(subset_models, scale = "adjr2", col = "red")

# C. Todos los modelos posibles y mejores subconjuntos (olsrr)
# k <- ols_step_all_possible(model_full) # Descomentar si se requiere ver la lista gigante
mejores_subs <- ols_step_best_subset(model_full)
print(mejores_subs)

# ==============================================================================
# 6. MODELO FINAL SELECCIONADO (Ejemplo: model6)
# ==============================================================================
# Ajusta aquí las variables definitivas según tus criterios estadísticos (Cp, AIC, R2)
model_final <- lm(PEVI ~ LDOR + CUEL, data = data1)
summary(model_final)

# Reportes visuales elegantes del modelo final
forest_model(model_final)
cat("R2 Computado:", performance::r2(model_final)$R2, "\n")
cat("AIC:", AIC(model_final), " | BIC:", BIC(model_final), "\n")

# ==============================================================================
# 7. VALIDACIÓN DE SUPUESTOS DEL MODELO FINAL
# ==============================================================================
residuos <- residuals(model_final)

# --- Gráficos de Diagnóstico ---
par(mfrow = c(2, 2))
plot(model_final, col = "blue", pch = 16) # Genera los 4 gráficos clave de residuos de golpe

par(mfrow = c(1, 2))
hist(residuos, main = "Histograma de Errores", col = "lightgray")
qqnorm(residuos); qqline(residuos, col = "red")

# --- Pruebas de Normalidad ---
eval_normalidad <- list(
  Shapiro_Wilk = shapiro.test(residuos),
  Kolmogorov_Smirnov = nortest::lillie.test(residuos),
  Jarque_Bera = moments::jarque.test(residuos),
  Anderson_Darling = nortest::ad.test(residuos)
)
print(eval_normalidad)

# --- Pruebas de Homocedasticidad (Varianza Constante) ---
cat("\n--- Pruebas de Homocedasticidad ---\n")
car::ncvTest(model_final)
lmtest::bptest(model_final)

# --- Pruebas de Independencia (Autocorrelación) ---
cat("\n--- Pruebas de Independencia ---\n")
car::durbinWatsonTest(model_final)
lawstat::runs.test(residuos)

# --- Detección de Outliers ---
cat("\n--- Test de datos anómalos ---\n")
car::outlierTest(model_final)

# Multicolinealidad del modelo final (Debe ser < 10, idealmente < 5)
cat("\n--- VIF Final ---\n")
car::vif(model_final)