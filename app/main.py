import logging
import os
import shutil
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from uuid import UUID, uuid4

import httpx
from fastapi import FastAPI, HTTPException, UploadFile
from groq import GroqError
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.types import Command
from openrouter.errors import NoResponseError, OpenRouterError
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool
from pydantic import BaseModel

from app.grafo import crear_grafo  # también carga .env, a través de servicios.py
from app.servicios import LIMITE_MODELO, TiempoVencido

FORMATOS = {
    ".ogg", ".opus", ".oga", ".mp3", ".m4a", ".mp4",
    ".wav", ".webm", ".flac", ".mpeg", ".mpga",
}
TAMANO_MAXIMO = 25 * 1024 * 1024  # 25 MB

# langchain-openrouter usa ValueError cuando OpenRouter contesta 200 con un error adentro.
ERRORES_EXTERNOS = (
    GroqError,
    OpenRouterError,
    NoResponseError,
    httpx.HTTPError,
    ValueError,
    TiempoVencido,
)

log = logging.getLogger("uvicorn.error")

# Audios que se están procesando ahora: evita que dos pedidos avancen el mismo a la vez.
en_proceso: set[str] = set()
candado = Lock()


class Revision(BaseModel):
    aprobado: bool
    cambio: str | None = None


class Respuesta(BaseModel):
    id: str
    estado: str
    transcripcion: str | None = None
    intencion: str | None = None
    borrador: str | None = None
    cambios: int = 0


@asynccontextmanager
async def lifespan(app: FastAPI):
    opciones = {"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row}
    # Al salir del with (cuando se apaga la app) se cierra el pool.
    with ConnectionPool(os.environ["DATABASE_URL"], kwargs=opciones) as pool:
        memoria = PostgresSaver(pool)
        memoria.setup()  # crea las tablas si no existen
        app.state.grafo = crear_grafo(memoria)
        yield


app = FastAPI(title="Asistente de audios", lifespan=lifespan)


# --- Funciones de ayuda ---


def configuracion(id: str) -> dict:
    return {"configurable": {"thread_id": id}}


def buscar(id: str):
    """Devuelve el id normalizado y lo último que guardó el grafo, o 404."""
    try:
        id = str(UUID(id))
    except ValueError:
        raise HTTPException(404, "No existe un audio con ese id.") from None
    foto = app.state.grafo.get_state(configuracion(id))
    if foto.created_at is None:
        raise HTTPException(404, "No existe un audio con ese id.")
    return id, foto


def armar_respuesta(id: str) -> Respuesta:
    id, foto = buscar(id)
    if id in en_proceso:
        estado = "en_curso"
    elif foto.interrupts:
        estado = "esperando_revision"
    elif foto.next:  # quedó un paso sin terminar
        estado = "fallo"
    else:
        estado = foto.values["estado"]

    datos = {c: foto.values.get(c) for c in ("transcripcion", "intencion", "borrador")}
    return Respuesta(id=id, estado=estado, cambios=foto.values.get("cambios", 0), **datos)


@contextmanager
def reservar(id: str):
    """Marca el audio como en proceso, o 409 si ya lo está."""
    with candado:
        if id in en_proceso:
            raise HTTPException(409, "Este audio ya se está procesando.")
        en_proceso.add(id)
    try:
        yield
    finally:
        en_proceso.discard(id)


def ejecutar(id: str, entrada) -> None:
    """Avanza el grafo hasta la pausa o el final. Si falla un servicio externo, 502."""
    try:
        app.state.grafo.invoke(entrada, configuracion(id))
    except ERRORES_EXTERNOS as error:
        # Solo se registra el tipo: el texto del error puede traer datos internos.
        log.error("Falló el audio %s: %s", id, type(error).__name__)
        _, foto = buscar(id)
        if isinstance(error, TiempoVencido):
            mensaje = (
                f"El modelo no respondió en {LIMITE_MODELO} segundos con el audio {id}. "
                f"Podés usar /audios/{id}/reintentar."
            )
        elif "transcripcion" in foto.values:
            mensaje = f"Falló OpenRouter con el audio {id}. Podés usar /audios/{id}/reintentar."
        else:
            mensaje = f"Falló Groq al transcribir el audio {id}. Volvé a subirlo."
        raise HTTPException(502, {"id": id, "mensaje": mensaje}) from None


# --- Endpoints ---


@app.post("/audios")
def subir_audio(archivo: UploadFile) -> Respuesta:
    extension = Path(archivo.filename or "").suffix.lower()
    if extension not in FORMATOS:
        raise HTTPException(415, "Formato de audio no aceptado.")
    if not archivo.size:
        raise HTTPException(400, "El archivo está vacío.")
    if archivo.size > TAMANO_MAXIMO:
        raise HTTPException(413, "El audio supera los 25 MB.")
    if extension in {".opus", ".oga"}:
        extension = ".ogg"

    id = str(uuid4())
    # La carpeta se borra al salir del with, incluso si algo falla.
    with reservar(id), TemporaryDirectory() as carpeta:
        ruta = Path(carpeta) / f"audio{extension}"
        with ruta.open("wb") as destino:
            shutil.copyfileobj(archivo.file, destino)
        ejecutar(id, {"ruta_audio": str(ruta)})
    return armar_respuesta(id)


@app.get("/audios/{id}")
def ver_audio(id: str) -> Respuesta:
    return armar_respuesta(id)


@app.post("/audios/{id}/revision")
def revisar_audio(id: str, revision: Revision) -> Respuesta:
    cambio = (revision.cambio or "").strip()
    if not revision.aprobado and not cambio:
        raise HTTPException(422, "Si no aprobás el borrador, cambio es obligatorio.")

    id, _ = buscar(id)
    with reservar(id):
        _, foto = buscar(id)  # se lee con el audio ya reservado
        if not foto.interrupts:
            raise HTTPException(409, "Este audio no está esperando revisión.")
        ejecutar(id, Command(resume={"aprobado": revision.aprobado, "cambio": cambio}))
    return armar_respuesta(id)


@app.post("/audios/{id}/reintentar")
def reintentar_audio(id: str) -> Respuesta:
    id, _ = buscar(id)
    with reservar(id):
        _, foto = buscar(id)
        if foto.interrupts or not foto.next:
            raise HTTPException(409, "Este audio no falló: no hay nada para reintentar.")
        if "transcripcion" not in foto.values:
            raise HTTPException(409, "El audio no llegó a transcribirse. Volvé a subirlo.")
        # Con None, el grafo sigue desde el último paso guardado.
        ejecutar(id, None)
    return armar_respuesta(id)
