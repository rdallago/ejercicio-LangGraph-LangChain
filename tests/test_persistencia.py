def test_la_pausa_sigue_guardada_despues_de_reiniciar(abrir_app):
    with abrir_app() as cliente:
        subida = cliente.post("/audios", files={"archivo": ("audio.ogg", b"audio")})
        antes = subida.json()
        assert antes["estado"] == "esperando_revision"

    # Al salir del with la app se cerró. Se abre de nuevo, con otra conexión.
    with abrir_app() as cliente:
        assert cliente.get(f"/audios/{antes['id']}").json() == antes

        respuesta = cliente.post(f"/audios/{antes['id']}/revision", json={"aprobado": True})
        assert respuesta.status_code == 200
        assert respuesta.json()["estado"] == "aprobado"
        assert respuesta.json()["borrador"] == antes["borrador"]
