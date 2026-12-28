import pytest

from app.servicios import sin_voz


def test_detecta_silencio():
    # Valores medidos con un audio en silencio.
    assert sin_voz({"no_speech_prob": 0.70, "avg_logprob": -0.27})


@pytest.mark.parametrize(
    "segmento",
    [
        pytest.param({"no_speech_prob": 0.003, "avg_logprob": -0.05}, id="voz_clara"),
        pytest.param({"no_speech_prob": 0.32, "avg_logprob": -0.97}, id="voz_con_ruido"),
        pytest.param({"no_speech_prob": 0.80, "avg_logprob": -0.08}, id="texto_muy_seguro"),
    ],
)
def test_conserva_la_voz(segmento):
    assert not sin_voz(segmento)


@pytest.mark.parametrize(
    "segmento",
    [
        pytest.param({}, id="sin_datos"),
        pytest.param({"no_speech_prob": 0.9}, id="falta_avg_logprob"),
        pytest.param({"avg_logprob": -0.9}, id="falta_no_speech_prob"),
    ],
)
def test_si_faltan_datos_asume_que_hay_voz(segmento):
    assert not sin_voz(segmento)
