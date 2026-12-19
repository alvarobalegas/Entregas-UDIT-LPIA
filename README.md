# VaR del S&P 500 con HMM-LSTM: del notebook a un pipeline con Airflow, MinIO y FastAPI

**Máster Universitario en Inteligencia Artificial (UDIT)** · Lenguajes de Programación para IA
**Autor:** Álvaro Manuel Balegas López

Estimación del **Valor en Riesgo (VaR)** a 1 día del S&P 500 (`^GSPC`, desde 1990) con una red LSTM que reconoce regímenes de mercado (calma, tensión y crisis) inicializada con un HMM, siguiendo a Arimond et al. (2020). El modelo se compara con los métodos clásicos (Histórico, Normal y GARCH-t).

El proyecto tiene dos partes:

1. **El notebook**, donde está todo el análisis: EDA, modelos, validación y test.
2. **El pipeline**, que pone el modelo en funcionamiento con tres programas en Docker. Airflow lee los datos y entrena el modelo, MinIO lo guarda y la API lo usa para calcular el VaR.

## Contenido

| Ruta | Qué es |
|---|---|
| `VaR_HMM_LSTM_SP500.ipynb` | Notebook: EDA, t de Student, Monte Carlo, GARCH, HMM, red HMM-LSTM en PyTorch, validación, test 2018-2025, prueba con 2026 y exportación del modelo |
| `var_predict.py` | Calcula el VaR por línea de comandos con el modelo de `models/` |
| `data/gspc.csv` | Precios de cierre del S&P 500 desde 1990 |
| `models/` | Modelo entrenado en el notebook: `var_hmm_lstm.pt` (pesos) y `var_config.pkl` (configuración) |
| `results/` | Resultados del backtest y datos de la web de la presentación |
| `presentacion/` | Web de la presentación (`index.html`) |
| `docker-compose.yml` | Arranca los tres contenedores del pipeline |
| `airflow/` | El DAG de 3 pasos (`dags/`) y la receta de su contenedor (`Dockerfile`) |
| `api/` | La aplicación FastAPI (`app/`) y la receta de su contenedor (`Dockerfile`) |
| `version_anterior/` | La primera entrega de la clase 4: SPY con Gradient Boosting cuantílico |

## Resultados principales (notebook)

| Fase | Entrena con | Evalúa en | Resultado |
|---|---|---|---|
| 1 · Validación | 1990-2011 | 2012-2017 | Elegir la red: **HMM-LSTM-σ** (3 regímenes y factor de volatilidad) |
| 2 · Test | 1990-2017 | 2018-2025 | Violaciones del VaR 95 %: **5,22 %** (Kupiec p = 0,65) · VaR 99 %: **1,39 %** · mejor que GARCH-t (Diebold-Mariano: p = 0,000 al 95 % y 0,026 al 99 %) |
| 3 · Año en curso | 1990-2025 | 2026 | 15 violaciones del VaR 95 % en 231 sesiones (6,49 %) |

---

## El pipeline

```
┌────────────────────────────── docker compose ──────────────────────────────┐
│                                                                            │
│   Airflow  (localhost:8080)                                                │
│   ┌────────────┐     ┌─────────────────┐     ┌────────────────────┐        │
│   │ leer_datos │ ──► │ entrenar_modelo │ ──► │ subir_modelo_minio │        │
│   └────────────┘     └─────────────────┘     └─────────┬──────────┘        │
│                                                        │ .pt + .pkl + .csv │
│                                                        ▼                   │
│   API FastAPI  (localhost:8000)   descarga   MinIO  (localhost:9001)       │
│   ┌──────────────────────────┐ ◄──────────── ┌─────────────────────────┐   │
│   │ calcula el VaR y el ES   │               │ bucket modelos          │   │
│   └──────────────────────────┘               │ bucket datos            │   │
│        ▲ fecha y capital  │ VaR              └─────────────────────────┘   │
└────────┼──────────────────┼────────────────────────────────────────────────┘
         usuario ◄──────────┘
```

### Los 3 pasos del DAG (`airflow/dags/dag_var_sp500.py`)

| Paso | Qué hace |
|---|---|
| `leer_datos` | Descarga los precios del S&P 500 desde 1990 con `yfinance` y los guarda en `gspc.csv`. Si la bolsa de Nueva York aún no ha cerrado, quita la fila de hoy, porque su precio sería de media sesión |
| `entrenar_modelo` | Entrena la red HMM-LSTM-σ con todos los datos, con la misma receta que el notebook (código en `entrenamiento.py`). Tarda menos de un minuto |
| `subir_modelo_minio` | Sube `var_hmm_lstm.pt` y `var_config.pkl` al bucket `modelos`, y `gspc.csv` al bucket `datos`. Después avisa a la API para que cargue el modelo nuevo |

El orden lo fija una sola línea del DAG. `>>` significa "cuando termine el de la izquierda, empieza el de la derecha":

```python
paso_1 >> paso_2 >> paso_3
```

El DAG se ejecuta solo una vez al día (`schedule="@daily"`), siempre que Docker esté encendido. También se puede lanzar a mano desde la web de Airflow.

---

## Docker en 5 minutos

**El problema.** El proyecto necesita Python 3.12, PyTorch, Airflow y MinIO, cada uno con sus versiones. Instalar todo eso igual en otro ordenador es difícil. Docker empaqueta cada programa con todo lo que necesita, de forma que funciona igual en cualquier ordenador.

| Concepto | Qué es | En este proyecto |
|---|---|---|
| **Imagen** | Una "foto" congelada con el sistema, Python, las librerías y nuestro código. No cambia | `api` y `airflow` (las construimos nosotros) y `netvark/minio` (ya hecha) |
| **Dockerfile** | La receta para construir una imagen, paso a paso | `api/Dockerfile` y `airflow/Dockerfile` |
| **Contenedor** | Una imagen en marcha, como un programa abierto. Se puede borrar y volver a crear desde la imagen | Los tres que aparecen en `docker compose ps` |
| **docker-compose.yml** | Arranca varios contenedores a la vez y los conecta en una red privada. Dentro de esa red, cada contenedor se llama por su nombre | Por eso el DAG encuentra MinIO en `minio:9000` y la API en `api:8000` |
| **Puerto** | Conecta un puerto de tu ordenador con uno del contenedor | `"8000:8000"`: lo que abres en `localhost:8000` llega a la API |
| **Volumen** | Un disco que no se borra al apagar los contenedores | `minio_datos`: el modelo sigue en MinIO aunque apagues |

Un Dockerfile tiene muy pocas instrucciones. Este es, resumido, el de la API:

```dockerfile
FROM python:3.12-slim                 # parte de una imagen con Python ya instalado
WORKDIR /app                          # carpeta de trabajo dentro del contenedor
COPY requirements.txt .               # copia la lista de librerías...
RUN pip install -r requirements.txt   # ...y las instala (se hace una vez, al construir)
COPY app ./app                        # copia nuestro código
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]   # qué ejecutar al arrancar
```

La diferencia clave es entre **construir** y **arrancar**:

- `docker compose up --build` primero **construye** las imágenes siguiendo los Dockerfile (instala librerías y copia el código) y después **arranca** un contenedor de cada una.
- Si cambias el código, hay que volver a construir: `--build`.

---

## Cómo arrancarlo

**0.** Instala y abre **Docker Desktop**. En Settings → Resources dale al menos 6 GB de memoria.

**1.** En la terminal, dentro de esta carpeta:

```bash
docker compose up --build -d
```

La primera vez tarda unos minutos, porque descarga Airflow y PyTorch. `-d` deja los contenedores funcionando en segundo plano.

**2.** Comprueba que hay tres contenedores en marcha (`minio`, `airflow` y `api`):

```bash
docker compose ps
```

**3.** Abre **http://localhost:8000**. Verás el aviso *"Todavía no hay modelo"*. Es lo normal: MinIO está vacío hasta que el DAG se ejecute.

**4.** Abre **http://localhost:8080** (Airflow; espera uno o dos minutos a que arranque).

1. Activa el DAG **`var_sp500`** con el interruptor de su fila. Al activarlo, Airflow lanza una ejecución.
2. Si quieres, lanza otra a mano con **▶ Trigger**.
3. Entra en el DAG y abre la vista **Graph**: los tres pasos se ponen en verde en un minuto aproximadamente.
4. Si pulsas un paso y luego **Logs**, verás lo que ha impreso: las sesiones descargadas, la pérdida de cada semilla y los ficheros subidos.

**5.** Abre **http://localhost:9001** (MinIO, usuario `minioadmin`, contraseña `minioadmin`). En el bucket `modelos` están `var_hmm_lstm.pt` y `var_config.pkl`, y en `datos` está `gspc.csv`.

**6.** Vuelve a **http://localhost:8000** y recarga la página. La aplicación ya calcula el VaR con el modelo que ha entrenado Airflow. En `/docs` está la documentación de la API, y en `/presentacion` la web de la presentación.

### Comandos útiles

| Quiero… | Comando |
|---|---|
| Ver qué está encendido | `docker compose ps` |
| Ver lo que imprime un contenedor | `docker compose logs -f airflow` (o `api`, `minio`); Ctrl+C para salir |
| Apagar (MinIO conserva el modelo) | `docker compose down` |
| Volver a encender | `docker compose up -d` |
| Aplicar cambios en el código | `docker compose up --build -d` |
| Empezar de cero, borrando también lo guardado en MinIO | `docker compose down -v` |

### Si algo falla

- **`port is already allocated`.** Otro programa usa el puerto 8000, 8080, 9000 o 9001, por ejemplo una versión anterior de este proyecto. Apágala con `docker compose down` en su carpeta.
- **Un paso del DAG sale en rojo.** Púlsalo y abre **Logs**: la última línea dice el error. Si es `leer_datos`, normalmente es que no hay conexión a internet.
- **La aplicación sigue diciendo "Todavía no hay modelo".** Comprueba en Airflow que los tres pasos están en verde y en MinIO que el bucket `modelos` tiene los dos ficheros.
- **Al reconstruir, Airflow aparece vacío o con el DAG en pausa.** Es normal: el historial de Airflow vive dentro de su contenedor. El modelo no se pierde, porque está en MinIO.

---

## Sin Docker: notebook y línea de comandos

```bash
pip install -r requirements.txt
jupyter notebook VaR_HMM_LSTM_SP500.ipynb     # Run All: crea data/, models/, results/ y presentacion/index.html
python var_predict.py 2026-11-30 1000000      # VaR de la sesión siguiente para un capital de 1.000.000 €
python var_predict.py                         # usa la última fecha disponible
```

La API también se puede arrancar sin Docker, con el modelo de `models/`: `cd api && uvicorn app.main:app --reload`.
