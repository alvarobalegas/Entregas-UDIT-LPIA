# Imagen de la aplicación (FastAPI). El modelo NO va dentro: lo descarga de MinIO al arrancar.
FROM python:3.12-slim

WORKDIR /app

# 1. Librerías. PyTorch en su versión solo-CPU (solo se usa para leer el fichero .pt).
ENV PIP_DEFAULT_TIMEOUT=300
COPY requirements.txt .
RUN pip install --no-cache-dir --retries 10 torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir --retries 10 -r requirements.txt

# 2. Nuestro código
COPY app ./app

# 3. Arrancar el servidor web en el puerto 8000
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
