import os
from contextlib import contextmanager
from threading import Event

import psycopg
import pytest
from fastapi.testclient import TestClient
from langsmith import utils as langsmith_utils
from psycopg.conninfo import conninfo_to_dict, make_conninfo

# Al importar servicios se carga .env, que puede pisar DATABASE_URL.
# Por eso la base de pruebas se define después de este import.
from app import grafo, servicios
from app.main import app

BASE_TEST = "asistente_test"
URL_ORIGINAL = os.environ["DATABASE_URL"]

# Mismo servidor y usuario, pero siempre con la base de pruebas.
os.environ["DATABASE_URL"] = make_conninfo(URL_ORIGINAL, dbname=BASE_TEST)

VARIABLES_TRAZAS = (
    "LANGSMITH_TRACING",
    "LANGSMITH_TRACING_V2",
    "LANGCHAIN_TRACING",
    "LANGCHAIN_TRACING_V2",
)


def desactivar_trazas():
    """Evita enviar trazas a LangSmith, aunque .env lo tenga activado."""
    for variable in VARIABLES_TRAZAS:
        os.environ[variable] = "false"
    # LangSmith recuerda los valores que ya leyó: hay que hacer que los lea de nuevo.
    langsmith_utils.get_env_var.cache_clear()


desactivar_trazas()


class ServiciosFalsos:
    """Reemplaza a Groq y OpenRouter. Cada prueba cambia lo que necesita."""

    def __init__(self):
        self.transcripcion = "Quiero un turno para el martes."
        self.categoria = "turno"
        self.error = None  # si tiene una excepción, preguntar falla
        self.llamadas = []  # (instrucciones, mensaje) que recibió preguntar

    def transcribir_audio(self, ruta):
        return self.transcripcion

    def preguntar(self, instrucciones, mensaje):
        self.llamadas.append((instrucciones, mensaje))
        if self.error:
            raise self.error
        if instrucciones == grafo.PROMPT_CLASIFICAR:
            return self.categoria
        return "Borrador reescrito" if "<borrador>" in mensaje else "Primer borrador"


@pytest.fixture(autouse=True)
def falsos(monkeypatch):
    """Se aplica a todas las pruebas: ninguna llama a los servicios reales."""
    falsos = ServiciosFalsos()
    monkeypatch.setattr(grafo, "transcribir_audio", falsos.transcribir_audio)
    monkeypatch.setattr(grafo, "preguntar", falsos.preguntar)
    # Red de seguridad: sin clientes, una llamada real falla antes de salir a la red.
    monkeypatch.setattr(servicios, "groq", None)
    monkeypatch.setattr(servicios, "modelo", None)
    return falsos


@pytest.fixture
def colgado():
    """Una función que nunca responde. Al final de la prueba se libera su hilo."""
    fin = Event()
    yield lambda *_: fin.wait()
    fin.set()


def verificar_base():
    """Detiene todas las pruebas si DATABASE_URL no apunta a asistente_test."""
    url = os.environ["DATABASE_URL"]
    if conninfo_to_dict(url).get("dbname") != BASE_TEST:
        pytest.exit(f"DATABASE_URL no apunta a {BASE_TEST}: se detienen las pruebas.", 1)
    with psycopg.connect(url, connect_timeout=5) as conexion:
        base = conexion.execute("SELECT current_database()").fetchone()[0]
    if base != BASE_TEST:
        pytest.exit(f"La conexión no es a {BASE_TEST}: se detienen las pruebas.", 1)


@pytest.fixture(scope="session")
def base_de_pruebas():
    """Crea asistente_test si no existe."""
    # CREATE DATABASE se ejecuta desde "postgres", la base administrativa.
    url_admin = make_conninfo(URL_ORIGINAL, dbname="postgres")
    try:
        with psycopg.connect(url_admin, autocommit=True, connect_timeout=5) as conexion:
            existe = conexion.execute(
                "SELECT 1 FROM pg_database WHERE datname = %s", (BASE_TEST,)
            ).fetchone()
            if not existe:
                conexion.execute(f"CREATE DATABASE {BASE_TEST}")
    except psycopg.OperationalError:
        # Sin el detalle, para no mostrar los datos de conexión.
        pytest.exit("No se pudo conectar a PostgreSQL. ¿Está corriendo?", 1)


@pytest.fixture
def abrir_app(base_de_pruebas):
    """Devuelve una función que abre la app y la cierra al salir del with."""

    @contextmanager
    def abrir():
        verificar_base()  # antes de que la app toque la base
        with TestClient(app) as cliente:
            yield cliente

    return abrir


@pytest.fixture
def cliente(abrir_app):
    with abrir_app() as cliente:
        yield cliente
