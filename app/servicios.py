import os
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq
from langchain_openrouter import ChatOpenRouter
from langsmith import traceable

load_dotenv(override=True)
# Si LangSmith no responde, que la app igual pueda cerrarse sin quedar esperando.
os.environ.setdefault("LANGSMITH_USE_DAEMON", "true")

MODELO = "openrouter/free"  # o uno que termine en ":free"
if MODELO != "openrouter/free" and not MODELO.endswith(":free"):
    raise RuntimeError("El modelo configurado no es gratuito.")

groq = Groq(timeout=60, max_retries=1)
modelo = ChatOpenRouter(model=MODELO, max_tokens=4000, timeout=60_000, max_retries=1)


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


def preguntar(instrucciones: str, mensaje: str) -> str:
    respuesta = modelo.invoke([("system", instrucciones), ("human", mensaje)])
    texto = respuesta.text.strip()
    if not texto:
        raise ValueError("El modelo devolvió un texto vacío.")
    return texto