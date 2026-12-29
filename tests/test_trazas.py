from types import SimpleNamespace

from conftest import VARIABLES_TRAZAS, desactivar_trazas
from langgraph.checkpoint.memory import InMemorySaver
from langsmith import Client
from langsmith import utils as langsmith_utils

from app import servicios
from app.grafo import crear_grafo


def test_las_pruebas_corren_con_las_trazas_desactivadas():
    assert not langsmith_utils.tracing_is_enabled()


def test_no_se_envian_trazas_aunque_env_las_active(monkeypatch, tmp_path):
    enviadas = []
    monkeypatch.setattr(Client, "create_run", lambda *args, **kwargs: enviadas.append(kwargs))

    # Simula un .env con LangSmith activado.
    for variable in VARIABLES_TRAZAS:
        monkeypatch.setenv(variable, "true")
    langsmith_utils.get_env_var.cache_clear()
    assert langsmith_utils.tracing_is_enabled()

    desactivar_trazas()

    # Se prueba el grafo y también transcribir_audio, que tiene su propia traza.
    config = {"configurable": {"thread_id": "prueba"}}
    crear_grafo(InMemorySaver()).invoke({"ruta_audio": "audio.ogg"}, config)

    transcripciones = SimpleNamespace(create=lambda **_: SimpleNamespace(text="Hola"))
    groq_falso = SimpleNamespace(audio=SimpleNamespace(transcriptions=transcripciones))
    monkeypatch.setattr(servicios, "groq", groq_falso)
    audio = tmp_path / "audio.ogg"
    audio.write_bytes(b"audio")
    assert servicios.transcribir_audio(str(audio)) == "Hola"

    assert enviadas == []
