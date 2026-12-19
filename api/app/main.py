"""
Aplicación web del modelo de VaR (FastAPI).

    /               aplicación: calculadora de VaR con gráfico
    /presentacion   web de la presentación del trabajo
    /docs           documentación interactiva de la API (Swagger), para programadores

Arranque local:   uvicorn app.main:app --reload        (desde la carpeta api/)
En Docker el modelo se descarga de MinIO; hasta que el DAG de Airflow no lo sube, la API avisa de que no hay modelo.
"""
import os
from datetime import date
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .modelo import Modelo

ESTATICOS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
SIN_MODELO = ("Todavía no hay modelo. Ejecuta el DAG var_sp500 en Airflow (http://localhost:8080): "
              "entrena el modelo y lo sube a MinIO. Después recarga esta página.")

app = FastAPI(
    title="VaR del S&P 500 · HMM-LSTM",
    description="Valor en Riesgo a 1 día con la red HMM-LSTM entrenada en el notebook, comparado con GARCH-t, Normal e Histórico.",
    version="2.0.0",
)

# Al arrancar intentamos cargar el modelo. Si MinIO aún no lo tiene, la API arranca igualmente
# y lo cargará cuando el DAG llame a /recargar o en la primera petición en la que ya esté en MinIO.
modelo = Modelo()
try:
    modelo.recargar()
    print("Modelo cargado")
except Exception as error:
    print("Todavía no hay modelo:", error)


def comprobar_modelo():
    """Si el modelo aún no está cargado, lo intenta cargar otra vez (puede que MinIO ya lo tenga)."""
    if not modelo.cargado:
        try:
            modelo.recargar()
        except Exception:
            raise HTTPException(status_code=503, detail=SIN_MODELO)


class Retornos(BaseModel):
    retornos: List[float] = Field(..., min_length=250, description="Retornos logarítmicos diarios en %, del más antiguo al más reciente")
    capital: Optional[float] = Field(None, gt=0, description="Capital en euros (opcional)")


# ---------------------------------------------------------------- páginas
@app.get("/", include_in_schema=False)
def aplicacion():
    return FileResponse(os.path.join(ESTATICOS, "index.html"))


@app.get("/presentacion", include_in_schema=False)
def presentacion():
    return FileResponse(os.path.join(ESTATICOS, "presentacion.html"))


# ---------------------------------------------------------------- API
@app.get("/info")
def info():
    '''Información del modelo cargado.'''
    comprobar_modelo()
    return modelo.info()


@app.get("/health")
def salud():
    '''Comprobación de que el servicio está vivo (la usa Docker).'''
    return {"estado": "ok", "modelo_cargado": modelo.cargado}


@app.get("/var")
def var(fecha: Optional[date] = Query(None, description="Fecha AAAA-MM-DD; si se omite, la última disponible"),
        capital: Optional[float] = Query(None, gt=0, description="Capital en euros")):
    '''VaR y ES al 95 % y al 99 % para la sesión siguiente a la fecha indicada.'''
    comprobar_modelo()
    try:
        return modelo.var_para_fecha(fecha, capital)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/var/serie")
def var_serie(desde: date = Query(..., description="Primera sesión AAAA-MM-DD"),
              hasta: date = Query(..., description="Última sesión AAAA-MM-DD (máximo 800 sesiones)")):
    '''VaR que dio cada modelo para cada sesión de un rango, junto al retorno real.'''
    comprobar_modelo()
    try:
        return modelo.serie(desde, hasta)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/var/retornos")
def var_retornos(datos: Retornos):
    '''VaR para el día siguiente a una serie de retornos enviada por el usuario.'''
    comprobar_modelo()
    try:
        return modelo.var_desde_retornos(datos.retornos, datos.capital)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/recargar")
def recargar():
    '''Vuelve a cargar el modelo (desde MinIO en Docker). Lo llama el último paso del DAG.'''
    try:
        modelo.recargar()
    except Exception as error:
        raise HTTPException(status_code=503, detail="No se pudo cargar el modelo: " + str(error))
    respuesta = modelo.info()
    respuesta["estado"] = "recargado"
    return respuesta
