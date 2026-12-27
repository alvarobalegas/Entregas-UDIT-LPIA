"""
Entrenamiento del modelo HMM-LSTM-σ, el que elegimos en el notebook.
Lo usa el paso "entrenar_modelo" del pipeline.

Qué hace, en orden:
  1. Calcula los retornos diarios del S&P 500.
  2. Ajusta un HMM de 3 regímenes (calma, tensión, crisis). Da los valores iniciales de μ_k y σ_k.
  3. Entrena la red LSTM: con los últimos 30 días da la probabilidad de cada régimen (φ_k)
     y un factor de volatilidad e^s. El retorno de mañana sigue la mezcla  Σ φ_k · N(μ_k, (σ_k·e^s)²).
  4. Ajusta un GARCH(1,1)-t. No se usa para predecir: la aplicación lo muestra para comparar.
  5. Guarda el modelo en dos ficheros: var_hmm_lstm.pt (pesos de la red) y var_config.pkl (configuración).
"""
import copy
import os

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.optimize import minimize
from scipy.special import gammaln
from sklearn.preprocessing import StandardScaler

# Parámetros elegidos en el notebook
VENTANA = 30          # días de historia que ve la red
DIAS_FUTUROS = 5      # días siguientes que tiene que explicar cada ejemplo al entrenar
NEURONAS = 8          # tamaño de la capa LSTM
REGIMENES = 3         # calma, tensión y crisis
VALIDACION = 750      # últimas sesiones reservadas para la parada temprana
SEMILLAS = 5          # entrenamos 5 veces (como en el notebook) y nos quedamos con la mejor red
LOG_2PI = np.log(2 * np.pi)

torch.set_num_threads(1)   # red muy pequeña: con un solo hilo no compite con Airflow por la CPU de Docker


# ---------------------------------------------------------------- 2. HMM
def ajustar_hmm(r, n_regimenes, max_iteraciones=200, tolerancia=1e-7):
    """
    HMM gaussiano entrenado con el algoritmo de Baum-Welch.
    Devuelve la media y la volatilidad de cada régimen, ordenadas de menor a mayor volatilidad.
    """
    K = n_regimenes
    T = len(r)

    # Valores iniciales: regímenes de menor a mayor volatilidad, y probabilidad 0.9 de seguir en el mismo
    mu = np.zeros(K)
    sigma = r.std() * np.linspace(0.5, 1.8, K)
    A = np.full((K, K), 0.1 / (K - 1))
    np.fill_diagonal(A, 0.9)
    pi0 = np.full(K, 1.0 / K)

    log_ver_anterior = -np.inf
    for iteracion in range(max_iteraciones):
        # Probabilidad de cada retorno en cada régimen: B[t, k] = N(r_t | μ_k, σ_k)
        z = (r[:, None] - mu) / sigma
        B = np.exp(-0.5 * z ** 2) / (sigma * np.sqrt(2 * np.pi))

        # Paso E. Hacia delante: alpha[t, k] = P(régimen k en t | r_1..r_t).
        # c[t] reescala cada paso para que los números no se hagan diminutos.
        alpha = np.zeros((T, K))
        c = np.zeros(T)
        a = pi0 * B[0]
        c[0] = a.sum()
        alpha[0] = a / c[0]
        for t in range(1, T):
            a = (alpha[t - 1] @ A) * B[t]
            c[t] = a.sum()
            alpha[t] = a / c[t]

        # Hacia atrás
        beta = np.ones((T, K))
        for t in range(T - 2, -1, -1):
            beta[t] = (A @ (B[t + 1] * beta[t + 1])) / c[t + 1]

        gamma = alpha * beta     # P(régimen k en el día t | todos los datos)

        # Número esperado de pasos de cada régimen i a cada régimen j
        transiciones = np.zeros((K, K))
        for t in range(T - 1):
            transiciones += np.outer(alpha[t], B[t + 1] * beta[t + 1]) * A / c[t + 1]

        # Paso M: parámetros nuevos
        pi0 = gamma[0] / gamma[0].sum()
        A = transiciones / transiciones.sum(axis=1, keepdims=True)
        peso = gamma.sum(axis=0)
        mu = (gamma * r[:, None]).sum(axis=0) / peso
        sigma = np.sqrt((gamma * (r[:, None] - mu) ** 2).sum(axis=0) / peso)
        sigma = np.maximum(sigma, 1e-4)

        # ¿Ha dejado de mejorar la log-verosimilitud?
        log_ver = np.log(c).sum()
        if abs(log_ver - log_ver_anterior) < tolerancia * abs(log_ver):
            break
        log_ver_anterior = log_ver

    orden = np.argsort(sigma)    # régimen 0 = calma ... último régimen = crisis
    return mu[orden], sigma[orden]


# ---------------------------------------------------------------- 3. Red LSTM
class RedHMMLSTM(nn.Module):
    """
    Ventana (30 días × 2 variables) → LSTM → head  → probabilidad de cada régimen (φ_k)
                                          └→ scale → factor de volatilidad s
    Los nombres lstm, head, scale, mu_k y log_sigma_k son los mismos que en el notebook,
    porque la API busca los pesos por esos nombres.
    """

    def __init__(self, mu_inicial, sigma_inicial):
        super().__init__()
        self.lstm = nn.LSTM(input_size=2, hidden_size=NEURONAS, batch_first=True)
        self.head = nn.Linear(NEURONAS, REGIMENES)
        self.scale = nn.Linear(NEURONAS, 1)
        self.mu_k = nn.Parameter(torch.tensor(mu_inicial, dtype=torch.float32))
        self.log_sigma_k = nn.Parameter(torch.log(torch.tensor(sigma_inicial, dtype=torch.float32)))

        # Misma inicialización que en el notebook
        with torch.no_grad():
            self.lstm.bias_ih_l0.zero_()
            self.lstm.bias_hh_l0.zero_()
            self.lstm.bias_ih_l0[NEURONAS:2 * NEURONAS] = 1.0   # puerta de olvido: empieza "recordando"
            self.head.bias.zero_()
            nn.init.normal_(self.scale.weight, std=0.01)       # empieza con s ≈ 0, es decir, factor e^s ≈ 1
            self.scale.bias.zero_()

    def forward(self, x):
        salida, (h, c) = self.lstm(x)
        h = h[-1]                                      # estado de la LSTM tras el último día de la ventana
        logits = self.head(h)                          # el softmax de esto da φ_k
        log_sigma = self.log_sigma_k + self.scale(h)   # ln(σ_k · e^s) = ln σ_k + s
        return logits, log_sigma


def perdida(red, X, Y):
    """NLL media de la mezcla:  −ln Σ_k φ_k · N(y | μ_k, σ_k·e^s),  sobre los 5 días siguientes."""
    logits, log_sigma = red(X)
    log_phi = torch.log_softmax(logits, dim=1)                                  # (ejemplos, K)
    z = (Y.unsqueeze(2) - red.mu_k) / torch.exp(log_sigma).unsqueeze(1)          # (ejemplos, 5, K)
    log_normal = -0.5 * z ** 2 - log_sigma.unsqueeze(1) - 0.5 * LOG_2PI
    return -torch.logsumexp(log_phi.unsqueeze(1) + log_normal, dim=2).mean()


def crear_ventanas(F, R):
    """Cada ejemplo: X = las variables de los 30 días hasta t,  Y = los retornos de t+1 a t+5."""
    X = []
    Y = []
    posiciones = []
    for t in range(VENTANA - 1, len(R) - DIAS_FUTUROS):
        X.append(F[t - VENTANA + 1:t + 1])
        Y.append(R[t + 1:t + 1 + DIAS_FUTUROS])
        posiciones.append(t)
    return np.array(X), np.array(Y), np.array(posiciones)


def entrenar_red(X_ent, Y_ent, X_val, Y_val, mu0, sigma0, semilla, epocas=80, lote=128, paciencia=8):
    """Adam con parada temprana: nos quedamos con los pesos de la época con menor pérdida en validación."""
    torch.manual_seed(semilla)
    generador = np.random.default_rng(semilla)
    red = RedHMMLSTM(mu0, sigma0)

    X_ent = torch.tensor(X_ent, dtype=torch.float32)
    Y_ent = torch.tensor(Y_ent, dtype=torch.float32)
    X_val = torch.tensor(X_val, dtype=torch.float32)
    Y_val = torch.tensor(Y_val, dtype=torch.float32)

    # Regularización L2 solo en las matrices de pesos, como en el notebook
    con_regularizacion = []
    sin_regularizacion = []
    for nombre, parametro in red.named_parameters():
        if "weight" in nombre:
            con_regularizacion.append(parametro)
        else:
            sin_regularizacion.append(parametro)
    optimizador = torch.optim.Adam([{"params": con_regularizacion, "weight_decay": 1e-4},
                                    {"params": sin_regularizacion, "weight_decay": 0.0}], lr=5e-3)

    mejor_perdida = np.inf
    mejores_pesos = None
    epocas_sin_mejorar = 0
    for epoca in range(epocas):
        red.train()
        orden = generador.permutation(len(X_ent))
        for inicio in range(0, len(X_ent), lote):
            indices = torch.tensor(orden[inicio:inicio + lote])
            loss = perdida(red, X_ent[indices], Y_ent[indices])
            optimizador.zero_grad()
            loss.backward()
            nn.utils.clip_grad_value_(red.parameters(), 5.0)
            optimizador.step()

        red.eval()
        with torch.no_grad():
            perdida_val = perdida(red, X_val, Y_val).item()
        if perdida_val < mejor_perdida - 1e-5:
            mejor_perdida = perdida_val
            mejores_pesos = copy.deepcopy(red.state_dict())
            epocas_sin_mejorar = 0
        else:
            epocas_sin_mejorar += 1
            if epocas_sin_mejorar >= paciencia:
                break

    red.load_state_dict(mejores_pesos)
    print("   semilla", semilla, "· épocas:", epoca + 1, "· pérdida en validación:", round(mejor_perdida, 4))
    return red, mejor_perdida


# ---------------------------------------------------------------- 4. GARCH(1,1)-t
def ajustar_garch_t(r):
    """GARCH(1,1) con errores t de Student, por máxima verosimilitud. Devuelve mu, omega, a, b, nu."""
    mu = r.mean()
    e = r - mu

    def menos_log_verosimilitud(parametros):
        omega, a, b, nu = parametros
        if a + b >= 0.9995:          # el modelo tiene que ser estacionario
            return 1e10
        # Varianza de cada día: s2[t] = omega + a·e[t-1]² + b·s2[t-1]
        s2 = np.zeros(len(e))
        s2[0] = e.var()
        for t in range(1, len(e)):
            s2[t] = omega + a * e[t - 1] ** 2 + b * s2[t - 1]
        log_ver = (gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(np.pi * (nu - 2))
                   - 0.5 * np.log(s2) - (nu + 1) / 2 * np.log1p(e ** 2 / (s2 * (nu - 2))))
        return -log_ver.sum()

    resultado = minimize(menos_log_verosimilitud, x0=[0.02, 0.08, 0.90, 6.0], method="L-BFGS-B",
                         bounds=[(1e-6, 1), (1e-4, 0.5), (0.5, 0.9995), (2.1, 60)])
    omega, a, b, nu = resultado.x
    return mu, omega, a, b, nu


# ---------------------------------------------------------------- todo junto
def entrenar_y_guardar(ruta_csv, carpeta_modelo):
    """Entrena el modelo con todos los datos del CSV y lo guarda en carpeta_modelo."""
    precios = pd.read_csv(ruta_csv, parse_dates=["Date"], index_col="Date")["Close"]
    retornos = 100 * np.log(precios).diff().dropna()          # retornos logarítmicos diarios, en %
    R = retornos.values
    print("Datos:", len(R), "retornos, del", retornos.index[0].date(), "al", retornos.index[-1].date())

    # 1. HMM: valores iniciales de μ_k y σ_k
    mu0, sigma0 = ajustar_hmm(R, REGIMENES)
    print("HMM · μ_k:", np.round(mu0, 3), "· σ_k:", np.round(sigma0, 3))

    # 2. Variables de la red: retorno y |retorno|, escaladas (media 0, desviación 1)
    variables = np.column_stack([R, np.abs(R)])
    escalador = StandardScaler().fit(variables)
    F = escalador.transform(variables)
    X, Y, posiciones = crear_ventanas(F, R)

    # Separación temporal: las últimas 750 sesiones son para la parada temprana.
    # Dejamos 5 días de hueco para que los objetivos de entrenamiento no caigan en validación.
    corte = len(R) - VALIDACION
    entrenamiento = posiciones < corte - DIAS_FUTUROS
    validacion = posiciones >= corte
    print("Ejemplos de entrenamiento:", entrenamiento.sum(), "· de validación:", validacion.sum())

    # 3. Red: varias semillas y nos quedamos con la de menor pérdida en validación
    mejor_red = None
    mejor_perdida = np.inf
    for semilla in range(SEMILLAS):
        red, perdida_val = entrenar_red(X[entrenamiento], Y[entrenamiento], X[validacion], Y[validacion],
                                        mu0, sigma0, semilla)
        if perdida_val < mejor_perdida:
            mejor_red = red
            mejor_perdida = perdida_val

    # 4. GARCH(1,1)-t para comparar en la aplicación
    mu_g, omega, a, b, nu = ajustar_garch_t(R)
    print("GARCH-t · a:", round(a, 4), "· b:", round(b, 4), "· ν:", round(nu, 2))

    # 5. Guardar, con el mismo formato que el notebook
    os.makedirs(carpeta_modelo, exist_ok=True)
    torch.save(mejor_red.state_dict(), os.path.join(carpeta_modelo, "var_hmm_lstm.pt"))
    configuracion = {
        "model": "HMM-LSTM-σ",
        "n_regimes": REGIMENES,
        "vol_scale": True,
        "hidden": NEURONAS,
        "window": VENTANA,
        "scaler": escalador,
        "alphas": (0.05, 0.01),
        "ticker": "^GSPC",
        "train_end": str(retornos.index[-1].date()),
        "garch_t": {"mu": float(mu_g), "omega": float(omega), "a": float(a), "b": float(b), "nu": float(nu)},
    }
    joblib.dump(configuracion, os.path.join(carpeta_modelo, "var_config.pkl"))
    print("Modelo guardado en", carpeta_modelo, "· pérdida en validación:", round(mejor_perdida, 4))
