# Imagen de Airflow + lo que necesitan nuestros 3 pasos (PyTorch, yfinance, cliente de MinIO...)
FROM apache/airflow:3.3.2-python3.12

# 1. Librerías. PyTorch en su versión solo-CPU, que pesa mucho menos.
#    "apache-airflow==3.3.2" se repite para que pip no cambie la versión de Airflow al instalar lo demás.
#    PIP_DEFAULT_TIMEOUT y --retries: si la conexión va lenta, pip espera y reintenta en vez de fallar.
#    --chown=airflow:0: los ficheros pasan a ser del usuario "airflow", que es quien ejecuta pip y los DAGs.
ENV PIP_DEFAULT_TIMEOUT=300
COPY --chown=airflow:0 requirements.txt /requirements.txt
RUN pip install --no-cache-dir --retries 10 torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir --retries 10 "apache-airflow==3.3.2" -r /requirements.txt

# 2. Nuestro código: el DAG y el entrenamiento
COPY --chown=airflow:0 dags/ /opt/airflow/dags/
