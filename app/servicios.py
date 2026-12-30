import os
import time
from contextvars import copy_context
from pathlib import Path
from threading import Thread

from dotenv import load_dotenv
from groq import Groq
from langchain_openrouter import ChatOpenRouter
from langsmith import traceable
from openrouter.utils import BackoffStrategy, RetryConfig

load_dotenv(override=True)
# Si LangSmith no responde, que la app igual pueda cerrarse sin quedar esperando.
os.environ.setdefault("LANGSMITH_USE_DAEMON", "true")

MODELO = "nvidia/nemotron-3.5-super-vl:free"  # siempre uno que termine en ":free"
if not MODELO.endswith(":free"):
    raise RuntimeError("El modelo configurado no es gratuito.")

LIMITE_MODELO = 60  # segundos en total para cada llamada al modelo, con sus reintentos

groq = Groq(timeout=60, max_retries=1)


def crear_modelo(**opciones) -> ChatOpenRouter:
    """Crea el modelo de la app, con reintentos que terminan antes de LIMITE_MODELO."""
    modelo = ChatOpenRouter(model=MODELO, max_tokens=4000, timeout=60_000, **opciones)
    # La librería reintenta durante 150 segundos o más. Acá (en milisegundos) deja de
    # hacerlo a los 45, con esperas de hasta 10, para no seguir después del límite.
    espera = BackoffStrategy(500, 10_000, 1.5, max_elapsed_time=45_000)
    modelo.client.sdk_configuration.retry_config = RetryConfig("backoff", espera, True)
    return modelo


modelo = crear_modelo()


# Para descartar un segmento se tienen que cumplir las dos condiciones.
MIN_SIN_VOZ = 0.6  # no_speech_prob: de 0 (hay voz) a 1 (no hay voz)
MAX_CONFIANZA = -0.2  # avg_logprob: cerca de 0, el modelo está seguro del texto


def sin_voz(segmento: dict) -> bool:
    # Si falta un dato, se asume que hay voz.
    return (
        segmento.get("no_speech_prob", 0) > MIN_SIN_VOZ
        and segmento.get("avg_logprob", 0) < MAX_CONFIANZA
    )


# En LangSmith aparece como un paso propio. Se envía la ruta, no el archivo de audio.
@traceable
def transcribir_audio(ruta: str) -> str:
    archivo = Path(ruta)
    respuesta = groq.audio.transcriptions.create(
        file=(archivo.name, archivo.read_bytes()),
        model="whisper-large-v3",
        language="es",
        response_format="verbose_json",  # agrega los datos de cada segmento
    )
    segmentos = getattr(respuesta, "segments", None) or []
    # Solo se descarta si ningún segmento parece tener voz.
    if segmentos and all(sin_voz(segmento) for segmento in segmentos):
        return ""
    return respuesta.text.strip()


class TiempoVencido(Exception):
    """Algo tardó más que su límite total."""


def con_limite(funcion, segundos: float):
    """Ejecuta funcion y deja de esperarla cuando se cumple el tiempo total.

    El timeout de la conexión no alcanza: se reinicia cada vez que llega algún dato.
    """
    salida = {}

    def ejecutar():
        try:
            salida["valor"] = funcion()
        except BaseException as error:
            salida["error"] = error

    # daemon=True: si queda colgado, no impide que el programa termine.
    # copy_context: conserva la traza de LangSmith dentro del hilo.
    hilo = Thread(target=copy_context().run, args=(ejecutar,), daemon=True)
    hilo.start()
    vence = time.monotonic() + segundos
    # Esperas cortas: en Windows, una larga no deja que Ctrl+C actúe enseguida.
    while hilo.is_alive() and (resto := vence - time.monotonic()) > 0:
        hilo.join(min(resto, 0.2))
    if "error" in salida:
        raise salida["error"]
    if "valor" not in salida:
        raise TiempoVencido(f"No terminó en {segundos:g} segundos.")
    return salida["valor"]


def preguntar(instrucciones: str, mensaje: str) -> str:
    mensajes = [("system", instrucciones), ("human", mensaje)]
    respuesta = con_limite(lambda: modelo.invoke(mensajes), LIMITE_MODELO)
    texto = respuesta.text.strip()
    if not texto:
        raise ValueError("El modelo devolvió un texto vacío.")
    return texto