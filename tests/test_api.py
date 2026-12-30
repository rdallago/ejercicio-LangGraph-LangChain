from types import SimpleNamespace
from uuid import uuid4

import httpx

from app import grafo, servicios

CAMPOS = {"id", "estado", "transcripcion", "intencion", "borrador", "cambios"}


def subir(cliente, nombre="audio.ogg", contenido=b"audio de prueba"):
    return cliente.post("/audios", files={"archivo": (nombre, contenido)})


def revisar(cliente, id, **decision):
    return cliente.post(f"/audios/{id}/revision", json=decision)


def test_subir_y_consultar_devuelve_200(cliente):
    respuesta = subir(cliente)
    assert respuesta.status_code == 200
    datos = respuesta.json()
    assert set(datos) == CAMPOS
    assert datos["estado"] == "esperando_revision"
    assert datos["borrador"] == "Primer borrador"

    consulta = cliente.get(f"/audios/{datos['id']}")
    assert consulta.status_code == 200
    assert consulta.json() == datos


def test_archivo_de_0_bytes_devuelve_400(cliente):
    respuesta = subir(cliente, contenido=b"")
    assert respuesta.status_code == 400
    assert respuesta.json()["detail"] == "El archivo está vacío."


def test_id_inexistente_devuelve_404(cliente):
    id = uuid4()
    assert cliente.get(f"/audios/{id}").status_code == 404
    assert revisar(cliente, id, aprobado=True).status_code == 404
    assert cliente.post(f"/audios/{id}/reintentar").status_code == 404


def test_revisar_dos_veces_devuelve_409(cliente):
    id = subir(cliente).json()["id"]
    primera = revisar(cliente, id, aprobado=True)
    assert primera.status_code == 200
    assert primera.json()["estado"] == "aprobado"

    assert revisar(cliente, id, aprobado=True).status_code == 409


def test_archivo_txt_devuelve_415(cliente):
    assert subir(cliente, nombre="notas.txt").status_code == 415


def test_rechazar_sin_cambio_devuelve_422(cliente):
    id = subir(cliente).json()["id"]
    assert revisar(cliente, id, aprobado=False).status_code == 422
    # La pausa sigue igual: todavía se puede revisar.
    assert cliente.get(f"/audios/{id}").json()["estado"] == "esperando_revision"


def test_si_falla_openrouter_devuelve_502_y_se_puede_reintentar(cliente, falsos):
    falsos.error = httpx.ConnectError("detalle interno")
    respuesta = subir(cliente)
    assert respuesta.status_code == 502
    assert "detalle interno" not in respuesta.text
    id = respuesta.json()["detail"]["id"]
    assert cliente.get(f"/audios/{id}").json()["estado"] == "fallo"

    falsos.error = None
    reintento = cliente.post(f"/audios/{id}/reintentar")
    assert reintento.status_code == 200
    assert reintento.json()["estado"] == "esperando_revision"


def test_si_el_modelo_no_responde_a_tiempo_devuelve_502_y_se_puede_reintentar(
    cliente, falsos, monkeypatch, colgado
):
    monkeypatch.setattr(servicios, "LIMITE_MODELO", 0.3)
    monkeypatch.setattr(servicios, "modelo", SimpleNamespace(invoke=colgado))
    monkeypatch.setattr(grafo, "preguntar", servicios.preguntar)
    respuesta = subir(cliente)
    assert respuesta.status_code == 502
    detalle = respuesta.json()["detail"]
    assert "El modelo no respondió en 60 segundos" in detalle["mensaje"]
    id = detalle["id"]
    assert cliente.get(f"/audios/{id}").json()["estado"] == "fallo"

    monkeypatch.setattr(grafo, "preguntar", falsos.preguntar)
    reintento = cliente.post(f"/audios/{id}/reintentar")
    assert reintento.status_code == 200
    assert reintento.json()["estado"] == "esperando_revision"
