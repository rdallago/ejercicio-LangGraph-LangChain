import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread

import pytest

from app import servicios


@pytest.fixture
def servidor_lento():
    """Servidor local que manda un espacio cada 0,1 segundos y nunca termina."""
    pedidos = []

    class Respuesta(BaseHTTPRequestHandler):
        def do_POST(self):
            pedidos.append(self.path)
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            for _ in range(20):  # 2 segundos: después se libera el hilo
                try:
                    self.wfile.write(b" ")
                    self.wfile.flush()
                except OSError:
                    return
                time.sleep(0.1)

        def log_message(self, *_):
            pass

    servidor = HTTPServer(("127.0.0.1", 0), Respuesta)
    Thread(target=servidor.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{servidor.server_port}", pedidos
    servidor.shutdown()
    servidor.server_close()


def test_el_modelo_es_fijo_y_gratuito():
    assert servicios.MODELO == "nvidia/nemotron-3.5-super-vl:free"
    assert servicios.crear_modelo(api_key="falsa").model_name == servicios.MODELO


def test_corta_aunque_sigan_llegando_datos(monkeypatch, servidor_lento):
    # Con la librería real: su timeout no actúa, porque la conexión sigue activa.
    url, pedidos = servidor_lento
    monkeypatch.setattr(servicios, "modelo", servicios.crear_modelo(api_key="falsa", base_url=url))
    monkeypatch.setattr(servicios, "LIMITE_MODELO", 1)
    inicio = time.monotonic()
    with pytest.raises(servicios.TiempoVencido):
        servicios.preguntar("Instrucciones", "Mensaje")
    assert time.monotonic() - inicio < 1.8
    assert len(pedidos) == 1


def test_los_reintentos_terminan_antes_del_limite():
    configuracion = servicios.crear_modelo(api_key="falsa").client.sdk_configuration.retry_config
    espera = configuracion.backoff
    # El último reintento empieza, como mucho, en la suma de los dos tiempos.
    assert espera.max_elapsed_time + espera.max_interval < servicios.LIMITE_MODELO * 1000
