"""
ANÁLISIS BIOMÉTRICO - ALPACAS RAZA SURI
CIP-La Raya, UNA-Puno, 2019
======================================
Objetivo: Encontrar el mejor modelo parsimonioso para
estimar el Peso Vivo (Y) con medidas biométricas (X1..X15)
mediante regresión múltiple con método STEPWISE.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor
import warnings
warnings.filterwarnings('ignore')

# ─── Configuración de estilo ──────────────────────────────────────────────────
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'axes.titlesize': 13,
    'axes.labelsize': 11,
    'figure.dpi': 120
})

# ─── Diccionario de variables ─────────────────────────────────────────────────
VAR_NAMES = {
    'ALZA': 'Alzada (cm)',
    'AGRU': 'Altura de la grupa (cm)',
    'ACBZ': 'Ancho de cabeza (mm)',
    'LCUE': 'Largo de cuello (cm)',
    'AMPL': 'Amplitud (cm)',
    'PROF': 'Profundidad (cm)',
    'LDOR': 'Largo dorsal (cm)',
    'PTOR': 'Perímetro torácico (cm)',
    'LCRA': 'Largo de caña (cm)',
    'LACA': 'Largo de cara (cm)',
    'ACAR': 'Ancho de caña (cm)',
    'LCAR': 'Largo de cabeza (cm)',
    'CUEL': 'Circunferencia de cuello (cm)',
    'PCUE': 'Perímetro de caña (cm)',
    'ACUE': 'Ancho de cuello (cm)',
    'PEVI': 'Peso Vivo (kg)'
}

# ══════════════════════════════════════════════════════════════════════════════
# 1. CARGA Y EXPLORACIÓN DE DATOS
# ══════════════════════════════════════════════════════════════════════════════
print("=" * 65)
print("  ANÁLISIS BIOMÉTRICO - ALPACAS RAZA SURI - CIP LA RAYA 2019")
print("=" * 65)

df = pd.read_excel('../alpaca_suri.xlsx')
Y_COL = 'PEVI'
X_COLS = [c for c in df.columns if c != Y_COL]

print(f"\n✔ Datos cargados: {df.shape[0]} alpacas, {df.shape[1]} variables")
print(f"  Variable dependiente (Y): {VAR_NAMES[Y_COL]}")
print(f"  Variables independientes (X): {len(X_COLS)}")
print(f"\n  Columnas: {list(df.columns)}")

# ──────────────────────────────────────────────────────────────────────────────
# 2. ESTADÍSTICA DESCRIPTIVA
# ──────────────────────────────────────────────────────────────────────────────
print("\n" + "─" * 65)
print("  1. ESTADÍSTICA DESCRIPTIVA")
print("─" * 65)

desc = df.describe().T
desc['cv%'] = (desc['std'] / desc['mean'] * 100).round(2)
desc = desc[['count', 'mean', 'std', 'min', 'max', 'cv%']]
desc.index = [VAR_NAMES.get(i, i) for i in desc.index]
desc.columns = ['N', 'Media', 'D.E.', 'Mín', 'Máx', 'CV%']
print(desc.round(3).to_string())

# ──────────────────────────────────────────────────────────────────────────────
# 3. MATRIZ DE CORRELACIONES CON PEVI
# ──────────────────────────────────────────────────────────────────────────────
print("\n" + "─" * 65)
print("  2. CORRELACIONES CON PESO VIVO (r de Pearson)")
print("─" * 65)

corr_results = []
for col in X_COLS:
    r, p = stats.pearsonr(df[col], df[Y_COL])
    sig = '***' if p < 0.001 else ('**' if p < 0.01 else ('*' if p < 0.05 else 'ns'))
    corr_results.append({'Variable': VAR_NAMES.get(col, col), 'Código': col,
                          'r': round(r, 4), 'p-valor': round(p, 4), 'Sig.': sig})

corr_df = pd.DataFrame(corr_results).sort_values('r', ascending=False)
print(corr_df.to_string(index=False))
print("\n  Significancia: *** p<0.001 | ** p<0.01 | * p<0.05 | ns: no sig.")

# ──────────────────────────────────────────────────────────────────────────────
# 4. REGRESIÓN STEPWISE (Forward-Backward)
# ──────────────────────────────────────────────────────────────────────────────
print("\n" + "─" * 65)
print("  3. SELECCIÓN DE VARIABLES - MÉTODO STEPWISE")
print("─" * 65)

def stepwise_selection(X, y, threshold_in=0.05, threshold_out=0.10):
    """Forward-Backward Stepwise basado en p-valor."""
    included = []
    steps_log = []
    
    while True:
        changed = False
        # Forward step
        excluded = [c for c in X.columns if c not in included]
        best_pval = threshold_in
        best_var = None
        for col in excluded:
            model = sm.OLS(y, sm.add_constant(X[included + [col]])).fit()
            pval = model.pvalues[col]
            if pval < best_pval:
                best_pval = pval
                best_var = col
        if best_var:
            included.append(best_var)
            changed = True
            model = sm.OLS(y, sm.add_constant(X[included])).fit()
            steps_log.append({
                'Paso': f'+{best_var}',
                'Acción': 'ENTRA',
                'R²': round(model.rsquared, 4),
                'R²_adj': round(model.rsquared_adj, 4),
                'AIC': round(model.aic, 2),
                'BIC': round(model.bic, 2),
                'p-valor': round(best_pval, 4)
            })
        
        # Backward step
        model = sm.OLS(y, sm.add_constant(X[included])).fit()
        pvalues = model.pvalues.iloc[1:]  # excluir constante
        worst_pval = pvalues.max()
        if worst_pval > threshold_out:
            worst_var = pvalues.idxmax()
            included.remove(worst_var)
            changed = True
            model = sm.OLS(y, sm.add_constant(X[included])).fit()
            steps_log.append({
                'Paso': f'-{worst_var}',
                'Acción': 'SALE',
                'R²': round(model.rsquared, 4),
                'R²_adj': round(model.rsquared_adj, 4),
                'AIC': round(model.aic, 2),
                'BIC': round(model.bic, 2),
                'p-valor': round(worst_pval, 4)
            })
        
        if not changed:
            break
    
    return included, pd.DataFrame(steps_log)

X = df[X_COLS]
y = df[Y_COL]

selected_vars, steps_df = stepwise_selection(X, y)

print("\n  Historial de pasos Stepwise:")
print(steps_df.to_string(index=False))
print(f"\n  ✔ Variables seleccionadas ({len(selected_vars)}): {selected_vars}")
print(f"    Nombres: {[VAR_NAMES.get(v,v) for v in selected_vars]}")

# ──────────────────────────────────────────────────────────────────────────────
# 5. MODELO FINAL
# ──────────────────────────────────────────────────────────────────────────────
print("\n" + "─" * 65)
print("  4. MODELO PARSIMONIOSO FINAL")
print("─" * 65)

X_sel = sm.add_constant(X[selected_vars])
modelo_final = sm.OLS(y, X_sel).fit()
print(modelo_final.summary())

# Ecuación del modelo
coefs = modelo_final.params
eq = f"\n  Ŷ (PEVI) = {coefs['const']:.4f}"
for var in selected_vars:
    signo = '+' if coefs[var] >= 0 else ''
    eq += f" {signo}{coefs[var]:.4f}×{var}"
print(eq)

# ──────────────────────────────────────────────────────────────────────────────
# 6. DIAGNÓSTICO DEL MODELO
# ──────────────────────────────────────────────────────────────────────────────
print("\n" + "─" * 65)
print("  5. DIAGNÓSTICO DEL MODELO")
print("─" * 65)

residuos = modelo_final.resid
fitted = modelo_final.fittedvalues

# Prueba de normalidad
_, p_norm = stats.shapiro(residuos)
print(f"\n  Prueba de Shapiro-Wilk (normalidad de residuos):")
print(f"    p-valor = {p_norm:.4f} → {'✔ Normalidad OK' if p_norm > 0.05 else '⚠ No normal'}")

# VIF (multicolinealidad)
if len(selected_vars) > 1:
    vif_data = pd.DataFrame()
    vif_data['Variable'] = selected_vars
    vif_data['VIF'] = [variance_inflation_factor(X[selected_vars].values, i)
                       for i in range(len(selected_vars))]
    vif_data['Interpretación'] = vif_data['VIF'].apply(
        lambda v: '✔ OK' if v < 5 else ('⚠ Moderado' if v < 10 else '✖ Alto'))
    print(f"\n  Factor de Inflación de Varianza (VIF):")
    print(vif_data.to_string(index=False))

# Métricas
rmse = np.sqrt(mean_squared_error(y, fitted))
mae = np.mean(np.abs(residuos))
print(f"\n  Métricas de ajuste:")
print(f"    R²          = {modelo_final.rsquared:.4f}  ({modelo_final.rsquared*100:.2f}% varianza explicada)")
print(f"    R² ajustado = {modelo_final.rsquared_adj:.4f}")
print(f"    RMSE        = {rmse:.4f} kg")
print(f"    MAE         = {mae:.4f} kg")
print(f"    AIC         = {modelo_final.aic:.2f}")
print(f"    BIC         = {modelo_final.bic:.2f}")
print(f"    F-estadístico = {modelo_final.fvalue:.4f} (p={modelo_final.f_pvalue:.6f})")

# ══════════════════════════════════════════════════════════════════════════════
# 7. FIGURAS
# ══════════════════════════════════════════════════════════════════════════════

# ── Figura 1: Mapa de calor de correlaciones ──────────────────────────────────
fig, ax = plt.subplots(figsize=(12, 10))
corr_matrix = df.corr()
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='RdYlGn',
            center=0, linewidths=0.5, ax=ax, annot_kws={'size': 8})
ax.set_title('Matriz de Correlaciones - Alpacas Suri CIP-La Raya 2019', 
             fontsize=14, fontweight='bold', pad=15)
labels = [VAR_NAMES.get(t.get_text(), t.get_text()) for t in ax.get_xticklabels()]
ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
ax.set_yticklabels(labels, fontsize=8)
plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/fig1_correlaciones.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n  ✔ Figura 1 guardada: fig1_correlaciones.png")

# ── Figura 2: Correlaciones con PEVI (barras) ─────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 6))
corr_pevi = df[X_COLS].corrwith(df[Y_COL]).sort_values()
colors = ['#d73027' if v < 0 else '#4575b4' for v in corr_pevi]
bars = ax.barh(range(len(corr_pevi)), corr_pevi.values, color=colors, edgecolor='white', height=0.7)
ax.set_yticks(range(len(corr_pevi)))
ax.set_yticklabels([f"{VAR_NAMES.get(v,v)} ({v})" for v in corr_pevi.index], fontsize=9)
ax.axvline(0, color='black', linewidth=0.8)
ax.set_xlabel('Coeficiente de correlación (r)', fontsize=11)
ax.set_title('Correlación de medidas biométricas con Peso Vivo\nAlpacas Suri - CIP-La Raya', 
             fontsize=13, fontweight='bold')
for bar, val in zip(bars, corr_pevi.values):
    ax.text(val + (0.01 if val >= 0 else -0.01), bar.get_y() + bar.get_height()/2,
            f'{val:.3f}', va='center', ha='left' if val >= 0 else 'right', fontsize=8)
plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/fig2_correlaciones_pevi.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✔ Figura 2 guardada: fig2_correlaciones_pevi.png")

# ── Figura 3: Diagnóstico del modelo (4 paneles) ──────────────────────────────
fig = plt.figure(figsize=(14, 10))
fig.suptitle(f'Diagnóstico del Modelo Parsimonioso\nVariables: {", ".join(selected_vars)}',
             fontsize=13, fontweight='bold')
gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.3)

# Panel 1: Valores ajustados vs observados
ax1 = fig.add_subplot(gs[0, 0])
ax1.scatter(fitted, y, color='steelblue', alpha=0.7, edgecolors='white', s=60)
lims = [min(fitted.min(), y.min()) - 1, max(fitted.max(), y.max()) + 1]
ax1.plot(lims, lims, 'r--', lw=1.5, label='Perfecta predicción')
ax1.set_xlabel('Valores Ajustados (Ŷ)')
ax1.set_ylabel('Peso Vivo Observado (kg)')
ax1.set_title('Observados vs Ajustados')
ax1.legend(fontsize=8)

# Panel 2: Residuos vs Ajustados
ax2 = fig.add_subplot(gs[0, 1])
ax2.scatter(fitted, residuos, color='darkorange', alpha=0.7, edgecolors='white', s=60)
ax2.axhline(0, color='red', linestyle='--', lw=1.5)
ax2.set_xlabel('Valores Ajustados (Ŷ)')
ax2.set_ylabel('Residuos')
ax2.set_title('Residuos vs Valores Ajustados')

# Panel 3: Histograma de residuos
ax3 = fig.add_subplot(gs[1, 0])
ax3.hist(residuos, bins=12, color='mediumseagreen', edgecolor='white', alpha=0.85)
mu, sigma = residuos.mean(), residuos.std()
x_norm = np.linspace(residuos.min(), residuos.max(), 100)
ax3.plot(x_norm, stats.norm.pdf(x_norm, mu, sigma) * len(residuos) * (residuos.max()-residuos.min())/12,
         'r-', lw=2, label=f'Normal(μ={mu:.2f}, σ={sigma:.2f})')
ax3.set_xlabel('Residuos')
ax3.set_ylabel('Frecuencia')
ax3.set_title(f'Distribución de Residuos\nShapiro p={p_norm:.4f}')
ax3.legend(fontsize=8)

# Panel 4: Q-Q plot
ax4 = fig.add_subplot(gs[1, 1])
(osm, osr), (slope, intercept, r) = stats.probplot(residuos, dist='norm')
ax4.scatter(osm, osr, color='purple', alpha=0.7, s=50, edgecolors='white')
ax4.plot(osm, slope * np.array(osm) + intercept, 'r--', lw=1.5)
ax4.set_xlabel('Cuantiles teóricos')
ax4.set_ylabel('Cuantiles observados')
ax4.set_title(f'Q-Q Plot Normal\nr = {r:.4f}')

plt.savefig('/mnt/user-data/outputs/fig3_diagnostico_modelo.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✔ Figura 3 guardada: fig3_diagnostico_modelo.png")

# ── Figura 4: Regresión parcial de cada variable seleccionada ─────────────────
n_sel = len(selected_vars)
cols_plot = min(n_sel, 3)
rows_plot = (n_sel + cols_plot - 1) // cols_plot
fig, axes = plt.subplots(rows_plot, cols_plot, figsize=(5*cols_plot, 4*rows_plot))
if n_sel == 1:
    axes = [axes]
else:
    axes = axes.flatten()

for i, var in enumerate(selected_vars):
    ax = axes[i]
    ax.scatter(df[var], df[Y_COL], color='steelblue', alpha=0.6, s=50, edgecolors='white')
    m, b, r_val, p_val, _ = stats.linregress(df[var], df[Y_COL])
    x_line = np.linspace(df[var].min(), df[var].max(), 100)
    ax.plot(x_line, m * x_line + b, 'r-', lw=2)
    ax.set_xlabel(VAR_NAMES.get(var, var), fontsize=9)
    ax.set_ylabel('Peso Vivo (kg)', fontsize=9)
    ax.set_title(f'{var}\nr={r_val:.3f}, p={p_val:.4f}', fontsize=10, fontweight='bold')

for j in range(i+1, len(axes)):
    axes[j].set_visible(False)

fig.suptitle('Relación Lineal: Variables Seleccionadas vs Peso Vivo\nAlpacas Suri - CIP-La Raya 2019',
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/fig4_regresion_parcial.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✔ Figura 4 guardada: fig4_regresion_parcial.png")

# ── Figura 5: Evolución del R² ajustado en stepwise ──────────────────────────
if len(steps_df) > 0:
    fig, ax = plt.subplots(figsize=(9, 5))
    colors_step = ['#2196F3' if a == 'ENTRA' else '#F44336' for a in steps_df['Acción']]
    bars = ax.bar(steps_df['Paso'], steps_df['R²_adj'], color=colors_step, 
                  edgecolor='white', width=0.6)
    ax.set_xlabel('Paso Stepwise')
    ax.set_ylabel('R² Ajustado')
    ax.set_title('Evolución del R² Ajustado - Método Stepwise\nAlpacas Suri - CIP-La Raya 2019',
                 fontsize=12, fontweight='bold')
    for bar, val in zip(bars, steps_df['R²_adj']):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f'{val:.4f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color='#2196F3', label='Variable entra'),
                        Patch(color='#F44336', label='Variable sale')], fontsize=9)
    ax.set_ylim(0, 1)
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig('/mnt/user-data/outputs/fig5_stepwise_r2.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  ✔ Figura 5 guardada: fig5_stepwise_r2.png")

print("\n" + "=" * 65)
print("  ANÁLISIS COMPLETADO")
print("  Archivos generados en /mnt/user-data/outputs/")
print("=" * 65)
