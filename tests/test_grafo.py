import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app.grafo import crear_grafo

CONFIG = {"configurable": {"thread_id": "prueba"}}


@pytest.fixture
def grafo():
    # Guarda en memoria: estas pruebas no necesitan PostgreSQL.
    return crear_grafo(InMemorySaver())


def iniciar(grafo):
    return grafo.invoke({"ruta_audio": "audio.ogg"}, CONFIG)


def decidir(grafo, aprobado, cambio=""):
    decision = {"aprobado": aprobado, "cambio": cambio}
    return grafo.invoke(Command(resume=decision), CONFIG)


def esta_en_pausa(grafo):
    return grafo.get_state(CONFIG).next == ("revisar",)


def test_aprobar_termina_el_flujo(grafo):
    resultado = iniciar(grafo)
    assert esta_en_pausa(grafo)
    assert resultado["borrador"] == "Primer borrador"

    resultado = decidir(grafo, aprobado=True)
    assert resultado["estado"] == "aprobado"
    assert resultado["cambios"] == 0
    assert not esta_en_pausa(grafo)


def test_pedir_un_cambio_reescribe_y_vuelve_a_pausar(grafo, falsos):
    iniciar(grafo)
    resultado = decidir(grafo, aprobado=False, cambio="Más corto")

    assert resultado["borrador"] == "Borrador reescrito"
    assert resultado["cambios"] == 1
    assert esta_en_pausa(grafo)
    # El modelo recibió el pedido y el borrador anterior.
    instrucciones, mensaje = falsos.llamadas[-1]
    assert "Más corto" in instrucciones
    assert "Primer borrador" in mensaje


def test_despues_de_3_cambios_termina_por_tope(grafo, falsos):
    iniciar(grafo)
    for numero in (1, 2, 3):
        resultado = decidir(grafo, aprobado=False, cambio="Otro cambio")
        assert resultado["cambios"] == numero
        assert esta_en_pausa(grafo)

    llamadas = len(falsos.llamadas)
    resultado = decidir(grafo, aprobado=False, cambio="Un cuarto cambio")
    assert resultado["estado"] == "tope_de_cambios"
    assert resultado["cambios"] == 3
    assert not esta_en_pausa(grafo)
    assert len(falsos.llamadas) == llamadas  # no volvió a reescribir


def test_sin_respuesta_termina_sin_redactar(grafo, falsos):
    falsos.categoria = "sin_respuesta"
    resultado = iniciar(grafo)

    assert resultado["estado"] == "sin_respuesta"
    assert "borrador" not in resultado
    assert not esta_en_pausa(grafo)


def test_audio_vacio_no_llama_al_modelo(grafo, falsos):
    falsos.transcripcion = ""
    resultado = iniciar(grafo)

    assert resultado["estado"] == "audio_vacio"
    assert resultado["intencion"] == "sin_respuesta"
    assert falsos.llamadas == []


def test_categoria_desconocida_pasa_a_consulta(grafo, falsos):
    falsos.categoria = "no estoy seguro"
    resultado = iniciar(grafo)

    assert resultado["intencion"] == "consulta"
    assert esta_en_pausa(grafo)
