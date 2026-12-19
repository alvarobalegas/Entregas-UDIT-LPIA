"""
DAG del proyecto: tres pasos que Airflow ejecuta en orden, uno detrás de otro.

    leer_datos  >>  entrenar_modelo  >>  subir_modelo_minio

1. leer_datos          Descarga los precios del S&P 500 desde 1990 (yfinance) y los guarda en un CSV.
2. entrenar_modelo     Entrena la red HMM-LSTM con esos datos (el código está en entrenamiento.py).
3. subir_modelo_minio  Sube el modelo y los datos a MinIO y avisa a la API para que cargue el modelo nuevo.

Los tres pasos se pasan la información a través de ficheros en la carpeta /opt/airflow/trabajo.
"""
import os
from datetime import datetime
from zoneinfo import ZoneInfo

from airflow.providers.standard.operators.python import PythonOperator
from airflow.sdk import DAG

# Ficheros que se pasan los pasos (dentro del contenedor de Airflow)
CARPETA = "/opt/airflow/trabajo"
RUTA_CSV = CARPETA + "/gspc.csv"
CARPETA_MODELO = CARPETA + "/modelo"

# Direcciones de los otros contenedores. Dentro de Docker, cada servicio se llama por su nombre.
MINIO_HOST = os.environ.get("MINIO_HOST", "minio:9000")
MINIO_USUARIO = os.environ.get("MINIO_USUARIO", "minioadmin")
MINIO_CLAVE = os.environ.get("MINIO_CLAVE", "minioadmin")
API_URL = os.environ.get("API_URL", "http://api:8000")


def leer_datos():
    """Paso 1: descarga los precios de cierre del S&P 500 y los guarda en gspc.csv."""
    import yfinance as yf

    datos = yf.download("^GSPC", start="1990-01-01", auto_adjust=True, progress=False)

    # Algunas versiones de yfinance devuelven las columnas con dos niveles: nos quedamos con el primero
    if datos.columns.nlevels > 1:
        datos.columns = datos.columns.get_level_values(0)

    # Si en Nueva York aún no ha cerrado la bolsa, la fila de hoy tiene un precio a medio día: la quitamos
    ahora_ny = datetime.now(ZoneInfo("America/New_York"))
    if ahora_ny.hour < 17:
        datos = datos[datos.index.date < ahora_ny.date()]

    precios = datos[["Close"]].dropna()
    if len(precios) < 5000:
        raise ValueError("La descarga ha fallado: solo hay " + str(len(precios)) + " sesiones")

    os.makedirs(CARPETA, exist_ok=True)
    precios.to_csv(RUTA_CSV, index_label="Date")
    print("Sesiones guardadas:", len(precios), "· última:", precios.index[-1].date())


def entrenar_modelo():
    """Paso 2: entrena el HMM-LSTM con el CSV del paso 1 y guarda el modelo."""
    # Se importa aquí dentro (y no arriba) porque PyTorch tarda en cargar
    # y Airflow lee este fichero a menudo para ver si ha cambiado el DAG.
    import entrenamiento

    entrenamiento.entrenar_y_guardar(RUTA_CSV, CARPETA_MODELO)


def subir_modelo_minio():
    """Paso 3: sube el modelo al bucket "modelos" y los precios al bucket "datos" de MinIO."""
    import requests
    from minio import Minio

    cliente = Minio(MINIO_HOST, access_key=MINIO_USUARIO, secret_key=MINIO_CLAVE, secure=False)

    # Creamos los buckets la primera vez
    for bucket in ["modelos", "datos"]:
        if not cliente.bucket_exists(bucket_name=bucket):
            cliente.make_bucket(bucket_name=bucket)

    cliente.fput_object(bucket_name="modelos", object_name="var_hmm_lstm.pt",
                        file_path=CARPETA_MODELO + "/var_hmm_lstm.pt")
    cliente.fput_object(bucket_name="modelos", object_name="var_config.pkl",
                        file_path=CARPETA_MODELO + "/var_config.pkl")
    cliente.fput_object(bucket_name="datos", object_name="gspc.csv", file_path=RUTA_CSV)
    print("Subido a MinIO: modelos/var_hmm_lstm.pt, modelos/var_config.pkl y datos/gspc.csv")

    # Avisamos a la API para que descargue el modelo nuevo. Si la API está apagada, no pasa nada:
    # cargará el modelo de MinIO la próxima vez que arranque.
    try:
        respuesta = requests.post(API_URL + "/recargar", timeout=120)
        print("Respuesta de la API:", respuesta.status_code, respuesta.text[:200])
    except requests.exceptions.RequestException as error:
        print("No se pudo avisar a la API:", error)


with DAG(
    dag_id="var_sp500",
    description="Lee los datos del S&P 500, entrena el HMM-LSTM y sube el modelo a MinIO",
    start_date=datetime(2026, 12, 1),
    schedule="@daily",      # una vez al día, a medianoche UTC (la 1:00 en España), con Nueva York ya cerrada
    catchup=False,          # si el ordenador estaba apagado, no recupera los días perdidos
    tags=["var", "sp500"],
) as dag:

    paso_1 = PythonOperator(task_id="leer_datos", python_callable=leer_datos)
    paso_2 = PythonOperator(task_id="entrenar_modelo", python_callable=entrenar_modelo)
    paso_3 = PythonOperator(task_id="subir_modelo_minio", python_callable=subir_modelo_minio)

    paso_1 >> paso_2 >> paso_3
