"""
var_predict.py · VaR a 1 día del S&P 500 con el modelo HMM-LSTM (PyTorch) entrenado en el notebook.

Uso (desde la carpeta de la entrega):
    python var_predict.py 2026-11-30              -> VaR para la sesión siguiente al 30-nov-2026
    python var_predict.py 2026-11-30 1000000      -> además, la pérdida en euros para un capital de 1.000.000
    python var_predict.py                         -> usa la última fecha disponible en data/gspc.csv

Necesita models/var_hmm_lstm.pt, models/var_config.pkl y data/gspc.csv (los genera el notebook).
"""
import os
import sys

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import stats

WEIGHTS_PATH = os.path.join("models", "var_hmm_lstm.pt")
CONFIG_PATH = os.path.join("models", "var_config.pkl")
DATA_PATH = os.path.join("data", "gspc.csv")


# ---------------------------------------------------------------- 1. La red (misma clase que en el notebook)
class MixtureLSTM(nn.Module):
    def __init__(self, n_in=2, hidden=8, n_regimes=2, vol_scale=False):
        super().__init__()
        self.K, self.vol_scale = n_regimes, vol_scale
        self.lstm = nn.LSTM(input_size=n_in, hidden_size=hidden, batch_first=True)
        self.head = nn.Linear(hidden, n_regimes)
        self.scale = nn.Linear(hidden, 1) if vol_scale else None
        self.mu_k = nn.Parameter(torch.zeros(n_regimes))
        self.log_sigma_k = nn.Parameter(torch.zeros(n_regimes))

    def forward(self, x):
        _, (h_n, _) = self.lstm(x)
        h = h_n[-1]
        logits = self.head(h)
        log_sigma = self.log_sigma_k.expand(x.shape[0], -1)
        if self.vol_scale:
            log_sigma = log_sigma + self.scale(h)
        return logits, log_sigma

    @torch.no_grad()
    def predict(self, X):
        self.eval()
        logits, log_sigma = self(torch.as_tensor(X, dtype=torch.float32))
        return torch.softmax(logits, 1).numpy().astype(float), torch.exp(log_sigma).numpy().astype(float)


# ---------------------------------------------------------------- 2. Entrada por línea de comandos
fecha_txt = sys.argv[1] if len(sys.argv) > 1 else None
capital = None
if len(sys.argv) > 2:
    try:
        capital = float(sys.argv[2].replace(",", "."))
    except ValueError:
        sys.exit(f"Error: el capital debe ser un número (recibido: {sys.argv[2]!r}).")

for ruta in (WEIGHTS_PATH, CONFIG_PATH, DATA_PATH):
    if not os.path.exists(ruta):
        sys.exit(f"Falta {ruta}. Ejecuta primero el notebook completo.")


# ---------------------------------------------------------------- 3. Carga del modelo y de los datos
cfg = joblib.load(CONFIG_PATH)
net = MixtureLSTM(2, cfg["hidden"], cfg["n_regimes"], vol_scale=cfg["vol_scale"])
net.load_state_dict(torch.load(WEIGHTS_PATH))
L = cfg["window"]

close = pd.read_csv(DATA_PATH, parse_dates=["Date"], index_col="Date")["Close"].astype(float).sort_index()
ret = 100 * np.log(close).diff().dropna()              # retornos logarítmicos diarios en %
R = ret.values

if fecha_txt is None:
    pos = len(R) - 1
else:
    try:
        fecha = pd.Timestamp(fecha_txt)
    except ValueError:
        sys.exit(f"Error: fecha no válida {fecha_txt!r}. Usa el formato AAAA-MM-DD.")
    pos = int(np.searchsorted(ret.index, fecha, side="right")) - 1        # última sesión con fecha <= la pedida
if pos < max(L, 250):
    sys.exit(f"Error: se necesitan al menos {max(L, 250)} sesiones de historia hasta la fecha pedida.")
fecha_info = ret.index[pos]


# ---------------------------------------------------------------- 4. Predicción de la red
def cuantil_mezcla(alpha, phi, mu, sigma):
    '''Cuantil de la mezcla Σ φ_k N(μ_k, σ_k) por bisección.'''
    lo, hi = (mu - 10 * sigma).min(), (mu + 10 * sigma).max()
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if (phi * stats.norm.cdf((mid - mu) / sigma)).sum() < alpha:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def es_mezcla(alpha, q, phi, mu, sigma):
    z = (q - mu) / sigma
    return -(phi * (mu * stats.norm.cdf(z) - sigma * stats.norm.pdf(z))).sum() / alpha


F = cfg["scaler"].transform(np.column_stack([R, np.abs(R)]))           # mismo escalado que en el entrenamiento
phi, sigma = net.predict(F[None, pos - L + 1:pos + 1])
phi, sigma = phi[0], sigma[0]
mu = net.mu_k.detach().numpy().astype(float)
alphas = cfg["alphas"]

res = {cfg["model"]: {}}
for a in alphas:
    q = cuantil_mezcla(a, phi, mu, sigma)
    res[cfg["model"]][a] = (-q, es_mezcla(a, q, phi, mu, sigma))


# ---------------------------------------------------------------- 5. Rivales clásicos para comparar
gp = cfg["garch_t"]
e = R[:pos + 1] - gp["mu"]
s2 = e.var()
for x in e:                                             # recursión del GARCH: varianza prevista para el día siguiente
    s2 = gp["omega"] + gp["a"] * x**2 + gp["b"] * s2
nu = gp["nu"]; k = np.sqrt((nu - 2) / nu)
res["GARCH(1,1)-t"] = {}
for a in alphas:
    ta = stats.t.ppf(a, nu)
    q = gp["mu"] + np.sqrt(s2) * ta * k
    es = -(gp["mu"] - np.sqrt(s2) * k * stats.t.pdf(ta, nu) / a * (nu + ta**2) / (nu - 1))
    res["GARCH(1,1)-t"][a] = (-q, es)

ult = R[pos - 249:pos + 1]                              # últimos 250 días
m250, s250 = ult.mean(), ult.std(ddof=1)
res["Normal 250d"] = {a: (-(m250 + stats.norm.ppf(a) * s250), -(m250 - s250 * stats.norm.pdf(stats.norm.ppf(a)) / a)) for a in alphas}
res["Histórico 250d"] = {}
for a in alphas:
    q = np.quantile(ult, a)
    res["Histórico 250d"][a] = (-q, -ult[ult <= q].mean())


# ---------------------------------------------------------------- 6. Resultado
nombres = ["calma", "tensión", "crisis"] if cfg["n_regimes"] == 3 else ["calma", "turbulento"]
print(f"\n=== VaR a 1 día · S&P 500 ({cfg['ticker']}) ===")
print(f"Modelo: {cfg['model']} (entrenado con datos hasta {cfg['train_end']})")
print(f"Información hasta: {fecha_info.date()}  →  riesgo de la sesión siguiente")
if fecha_info <= pd.Timestamp(cfg["train_end"]):
    print("Nota: esa fecha está dentro del periodo de entrenamiento del modelo (resultado 'in-sample').")
print("\nProbabilidad de cada régimen para mañana:")
for n, p_, s_ in zip(nombres, phi, sigma):
    print(f"   {n:10s} {100 * p_:5.1f} %   (volatilidad diaria del régimen: {s_:.2f} %)")

print(f"\n{'Modelo':20s}" + "".join(f"{f'VaR {1 - a:.0%}':>10s}{f'ES {1 - a:.0%}':>10s}" for a in alphas))
for nombre, d in res.items():
    print(f"{nombre:20s}" + "".join(f"{d[a][0]:9.2f}%{d[a][1]:9.2f}%" for a in alphas))

a0 = alphas[0]
var0 = res[cfg["model"]][a0][0]
print(f"\nLectura: el {100 * a0:.0f} % de los días, el S&P 500 perderá más de un {var0:.2f} % (VaR {1 - a0:.0%} del modelo).")
if capital:
    print(f"Con un capital de {capital:,.0f}: pérdida que solo se superaría el {100 * a0:.0f} % de los días ≈ {capital * (1 - np.exp(-var0 / 100)):,.0f}")

if pos + 1 < len(R):                                    # si el día siguiente ya ocurrió, lo comparamos
    real = R[pos + 1]
    estado = "VIOLACIÓN: la pérdida superó al VaR" if real < -var0 else "sin violación"
    print(f"\nResultado real de {ret.index[pos + 1].date()}: {real:+.2f} %  →  {estado}")
