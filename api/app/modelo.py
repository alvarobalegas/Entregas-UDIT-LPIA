"""
Lógica de la API: carga el modelo HMM-LSTM y calcula el VaR.
Es el mismo cálculo que var_predict.py, organizado para que lo use la API.

De dónde saca el modelo:
  - En Docker (existe la variable MINIO_HOST): lo descarga de MinIO, donde lo sube el DAG de Airflow.
  - Sin Docker: usa las carpetas models/ y data/ del proyecto, las que genera el notebook.
"""
import os

import joblib
import numpy as np
import pandas as pd
from scipy import stats

MINIO_HOST = os.environ.get("MINIO_HOST", "")          # en Docker vale "minio:9000"; sin Docker, vacío
MINIO_USUARIO = os.environ.get("MINIO_USUARIO", "minioadmin")
MINIO_CLAVE = os.environ.get("MINIO_CLAVE", "minioadmin")

if MINIO_HOST:
    CARPETA_MODELO = "/tmp/modelo"                     # aquí se guardan los ficheros bajados de MinIO
    CARPETA_DATOS = "/tmp/modelo"
else:
    RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    CARPETA_MODELO = os.path.join(RAIZ, "models")
    CARPETA_DATOS = os.path.join(RAIZ, "data")

RUTA_PESOS = os.path.join(CARPETA_MODELO, "var_hmm_lstm.pt")
RUTA_CONFIG = os.path.join(CARPETA_MODELO, "var_config.pkl")
RUTA_DATOS = os.path.join(CARPETA_DATOS, "gspc.csv")
NOMBRES = {2: ["calma", "turbulento"], 3: ["calma", "tensión", "crisis"]}


def descargar_de_minio():
    """Baja de MinIO lo que sube el DAG: el modelo (bucket "modelos") y los precios (bucket "datos")."""
    from minio import Minio

    cliente = Minio(MINIO_HOST, access_key=MINIO_USUARIO, secret_key=MINIO_CLAVE, secure=False)
    os.makedirs(CARPETA_MODELO, exist_ok=True)
    cliente.fget_object(bucket_name="modelos", object_name="var_hmm_lstm.pt", file_path=RUTA_PESOS)
    cliente.fget_object(bucket_name="modelos", object_name="var_config.pkl", file_path=RUTA_CONFIG)
    cliente.fget_object(bucket_name="datos", object_name="gspc.csv", file_path=RUTA_DATOS)


def cargar_pesos(ruta):
    """Lee los pesos guardados con PyTorch y los pasa a arrays de NumPy."""
    import torch

    estado = torch.load(ruta, map_location="cpu", weights_only=True)
    pesos = {}
    for nombre in estado:
        pesos[nombre] = estado[nombre].detach().numpy().astype(float)
    return pesos


class Modelo:
    """Modelo cargado en memoria: pesos de la red, configuración y datos del S&P 500."""

    def __init__(self):
        self.cargado = False

    def recargar(self):
        """Carga el modelo. En Docker, primero lo descarga de MinIO."""
        if MINIO_HOST:
            descargar_de_minio()
        self.cfg = joblib.load(RUTA_CONFIG)
        self.W = cargar_pesos(RUTA_PESOS)
        close = pd.read_csv(RUTA_DATOS, parse_dates=["Date"], index_col="Date")["Close"].astype(float).sort_index()
        self.ret = 100 * np.log(close).diff().dropna()                       # retornos logarítmicos diarios en %
        self.R = self.ret.values
        gp = self.cfg["garch_t"]                                             # varianza GARCH prevista para cada día siguiente
        e = self.R - gp["mu"]; s2 = np.empty(len(e)); v = e.var()
        for i, x in enumerate(e):
            v = gp["omega"] + gp["a"] * x**2 + gp["b"] * v
            s2[i] = v
        self.garch_s2 = s2                                                   # garch_s2[t] = varianza para el día t+1
        self.cargado = True

    # ------------------------------------------------------------------ red neuronal (LSTM + mezcla)
    def _red(self, ventana):
        '''Misma LSTM que en PyTorch (puertas en orden i, f, g, o) para una ventana (L, 2) ya escalada.'''
        W, H = self.W, self.cfg["hidden"]
        sig = lambda x: 1.0 / (1.0 + np.exp(-x))
        h = np.zeros(H); c = np.zeros(H)
        for x in ventana:
            a = W["lstm.weight_ih_l0"] @ x + W["lstm.bias_ih_l0"] + W["lstm.weight_hh_l0"] @ h + W["lstm.bias_hh_l0"]
            i, f, g, o = sig(a[:H]), sig(a[H:2 * H]), np.tanh(a[2 * H:3 * H]), sig(a[3 * H:])
            c = f * c + i * g
            h = o * np.tanh(c)
        z = W["head.weight"] @ h + W["head.bias"]
        phi = np.exp(z - z.max()); phi /= phi.sum()                          # softmax: probabilidad de cada régimen
        s = float((W["scale.weight"] @ h + W["scale.bias"]).item()) if self.cfg["vol_scale"] else 0.0
        return phi, np.exp(W["log_sigma_k"]) * np.exp(s), float(np.exp(s))

    @staticmethod
    def _cuantil(alpha, phi, mu, sigma):
        lo, hi = (mu - 10 * sigma).min(), (mu + 10 * sigma).max()
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if (phi * stats.norm.cdf((mid - mu) / sigma)).sum() < alpha:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    @staticmethod
    def _es(alpha, q, phi, mu, sigma):
        z = (q - mu) / sigma
        return float(-(phi * (mu * stats.norm.cdf(z) - sigma * stats.norm.pdf(z))).sum() / alpha)

    # ------------------------------------------------------------------ cálculo del VaR
    def var_desde_retornos(self, R, capital=None):
        '''VaR para el día siguiente al último retorno de R (en %). Necesita al menos 250 retornos.'''
        R = np.asarray(R, float)
        L = self.cfg["window"]
        if len(R) < max(L, 250):
            raise ValueError(f"Se necesitan al menos {max(L, 250)} retornos diarios.")
        F = self.cfg["scaler"].transform(np.column_stack([R, np.abs(R)]))
        phi, sigma, factor = self._red(F[-L:])
        mu = self.W["mu_k"]
        modelos = {}
        res = {}
        for a in self.cfg["alphas"]:
            q = self._cuantil(a, phi, mu, sigma)
            res[a] = (-q, self._es(a, q, phi, mu, sigma))
        modelos[self.cfg["model"]] = res

        gp = self.cfg["garch_t"]                                             # GARCH(1,1)-t con los parámetros guardados
        e = R - gp["mu"]; s2 = e.var()
        for x in e:
            s2 = gp["omega"] + gp["a"] * x**2 + gp["b"] * s2
        nu = gp["nu"]; k = np.sqrt((nu - 2) / nu); res = {}
        for a in self.cfg["alphas"]:
            ta = stats.t.ppf(a, nu)
            res[a] = (-(gp["mu"] + np.sqrt(s2) * ta * k), -(gp["mu"] - np.sqrt(s2) * k * stats.t.pdf(ta, nu) / a * (nu + ta**2) / (nu - 1)))
        modelos["GARCH(1,1)-t"] = res

        ult = R[-250:]; m, sd = ult.mean(), ult.std(ddof=1)
        modelos["Normal 250d"] = {a: (-(m + stats.norm.ppf(a) * sd), -(m - sd * stats.norm.pdf(stats.norm.ppf(a)) / a)) for a in self.cfg["alphas"]}
        res = {}
        for a in self.cfg["alphas"]:
            q = np.quantile(ult, a); res[a] = (-q, -ult[ult <= q].mean())
        modelos["Histórico 250d"] = res

        def bloque(d):
            out = {}
            for a, (var, es) in d.items():
                nivel = f"{1 - a:.0%}".replace("%", "")
                out[f"var_{nivel}"] = round(float(var), 4)
                out[f"es_{nivel}"] = round(float(es), 4)
                if capital:
                    out[f"perdida_var_{nivel}_eur"] = round(float(capital * (1 - np.exp(-var / 100))), 2)
            return out

        nombres = NOMBRES.get(len(phi), [f"regimen_{k}" for k in range(len(phi))])
        return {
            "modelo": self.cfg["model"],
            "regimenes": [{"nombre": n, "probabilidad": round(float(p), 4), "volatilidad_diaria_pct": round(float(s), 4)}
                          for n, p, s in zip(nombres, phi, sigma)],
            "factor_volatilidad": round(factor, 4),
            "var_pct": {nombre: bloque(d) for nombre, d in modelos.items()},
        }

    def var_para_fecha(self, fecha=None, capital=None):
        '''VaR para la sesión siguiente a `fecha` (o a la última fecha disponible).'''
        if fecha is None:
            pos = len(self.R) - 1
        else:
            pos = int(np.searchsorted(self.ret.index, pd.Timestamp(fecha), side="right")) - 1
        if pos < 250:
            raise ValueError("No hay suficiente historia antes de esa fecha (hacen falta 250 sesiones).")
        out = self.var_desde_retornos(self.R[:pos + 1], capital)
        out["informacion_hasta"] = str(self.ret.index[pos].date())
        out["dentro_del_entrenamiento"] = bool(self.ret.index[pos] <= pd.Timestamp(self.cfg["train_end"]))
        if pos + 1 < len(self.R):                                            # si la sesión siguiente ya ocurrió, la comparamos
            real = float(self.R[pos + 1]); v95 = out["var_pct"][self.cfg["model"]]["var_95"]
            out["sesion_siguiente"] = {"fecha": str(self.ret.index[pos + 1].date()), "retorno_real_pct": round(real, 4),
                                       "violacion_var_95": bool(real < -v95)}
        if capital:
            out["capital"] = capital
        return out

    def _red_lote(self, X):
        '''La misma red para muchas ventanas a la vez. X: (N, L, 2).'''
        W, H = self.W, self.cfg["hidden"]
        sig = lambda x: 1.0 / (1.0 + np.exp(-x))
        h = np.zeros((len(X), H)); c = np.zeros((len(X), H))
        for t in range(X.shape[1]):
            a = X[:, t] @ W["lstm.weight_ih_l0"].T + W["lstm.bias_ih_l0"] + h @ W["lstm.weight_hh_l0"].T + W["lstm.bias_hh_l0"]
            i, f, g, o = sig(a[:, :H]), sig(a[:, H:2 * H]), np.tanh(a[:, 2 * H:3 * H]), sig(a[:, 3 * H:])
            c = f * c + i * g
            h = o * np.tanh(c)
        z = h @ W["head.weight"].T + W["head.bias"]
        phi = np.exp(z - z.max(1, keepdims=True)); phi /= phi.sum(1, keepdims=True)
        s = (h @ W["scale.weight"].T + W["scale.bias"])[:, 0] if self.cfg["vol_scale"] else np.zeros(len(h))
        return phi, np.exp(W["log_sigma_k"])[None, :] * np.exp(s)[:, None], np.exp(s)

    @staticmethod
    def _cuantil_lote(alpha, phi, mu, sigma):
        lo, hi = (mu - 10 * sigma).min(1), (mu + 10 * sigma).max(1)
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            below = (phi * stats.norm.cdf((mid[:, None] - mu) / sigma)).sum(1) < alpha
            lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
        return 0.5 * (lo + hi)

    def serie(self, desde, hasta, max_dias=800):
        '''VaR que habría dado cada modelo para cada sesión entre dos fechas (con la información del día anterior).'''
        idx = self.ret.index
        dias = np.arange(max(int(np.searchsorted(idx, pd.Timestamp(desde), side="left")), 251),
                         int(np.searchsorted(idx, pd.Timestamp(hasta), side="right")))
        if len(dias) == 0:
            raise ValueError("No hay sesiones con datos suficientes en ese rango.")
        if len(dias) > max_dias:
            raise ValueError(f"Rango demasiado largo: máximo {max_dias} sesiones.")
        L = self.cfg["window"]
        F = self.cfg["scaler"].transform(np.column_stack([self.R, np.abs(self.R)]))
        phi, sigma, factor = self._red_lote(np.stack([F[d - L:d] for d in dias]))
        mu = self.W["mu_k"]
        gp = self.cfg["garch_t"]; nu = gp["nu"]; k = np.sqrt((nu - 2) / nu)
        sg = np.sqrt(self.garch_s2[dias - 1])
        s = pd.Series(self.R)
        m250, s250 = s.rolling(250).mean().values[dias - 1], s.rolling(250).std().values[dias - 1]
        r = lambda a: [round(float(v), 4) for v in a]
        out = {"fechas": [str(idx[d].date()) for d in dias], "retorno": r(self.R[dias]), "modelo": self.cfg["model"],
               "regimenes": NOMBRES.get(phi.shape[1]), "pesos": [r(phi[:, j]) for j in range(phi.shape[1])], "factor": r(factor), "var": {}}
        for a in self.cfg["alphas"]:
            nivel = f"{1 - a:.0%}".replace("%", "")
            out["var"][nivel] = {self.cfg["model"]: r(-self._cuantil_lote(a, phi, mu, sigma)),
                                 "GARCH(1,1)-t": r(-(gp["mu"] + sg * stats.t.ppf(a, nu) * k)),
                                 "Normal 250d": r(-(m250 + stats.norm.ppf(a) * s250))}
        return out

    def info(self):
        return {"modelo": self.cfg["model"], "entrenado_hasta": self.cfg["train_end"], "ticker": self.cfg["ticker"],
                "regimenes": self.cfg["n_regimes"], "ventana_dias": self.cfg["window"],
                "datos_desde": str(self.ret.index[0].date()), "datos_hasta": str(self.ret.index[-1].date()),
                "niveles": [f"{1 - a:.0%}" for a in self.cfg["alphas"]],
                "origen": "MinIO (bucket modelos)" if MINIO_HOST else "carpeta models/ del notebook"}
