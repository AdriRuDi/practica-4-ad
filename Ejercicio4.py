import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

df = pd.read_csv("regresion_pm25.csv")
modelo_simple = smf.ols("pm25 ~ trafico_veh_hora", data=df).fit()

# ---------- Ejercicio 4a ----------
x0 = 600
x, y = df["trafico_veh_hora"], df["pm25"]
n = len(df)

x_bar = x.mean()
Sxx = ((x - x_bar) ** 2).sum()
alpha_hat, beta_hat = modelo_simple.params
S = np.sqrt(modelo_simple.ssr / (n - 2))       
t = stats.t.ppf(0.975, df=n - 2)

y0_hat = alpha_hat + beta_hat * x0
h = 1 / n + (x_bar - x0) ** 2 / Sxx

margen_ic = t * S * np.sqrt(h)
margen_ip = t * S * np.sqrt(1 + h)           

print(f"pm25 ajustado (x0={x0}): {y0_hat:.4f}")
print(f"IC 95% media condicional: [{y0_hat - margen_ic:.4f}, {y0_hat + margen_ic:.4f}]")
print(f"IP 95% observación nueva: [{y0_hat - margen_ip:.4f}, {y0_hat + margen_ip:.4f}]")

# Comprobación con statsmodels
pred = modelo_simple.get_prediction(pd.DataFrame({"trafico_veh_hora": [x0]}))
print(pred.summary_frame(alpha=0.05))           

# ---------- Ejercicio 4b: amplitudes ----------
print(f"Amplitud IC: {2*margen_ic:.4f}  |  Amplitud IP: {2*margen_ip:.4f}  |  Ratio: {margen_ip/margen_ic:.2f}")