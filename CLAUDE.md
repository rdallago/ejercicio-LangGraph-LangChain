# Asistente de audios

API que transcribe un audio, detecta la intención y redacta un borrador de respuesta. Una persona lo aprueba o pide cambios; la app no envía nada a nadie. Es un proyecto para aprender LangGraph: preferí código simple, con comentarios cortos en español.

## Cómo avanza el grafo

`transcribir` → `clasificar` → `redactar` → `revisar`

- Termina después de `clasificar` si la intención es `sin_respuesta` o el audio está vacío.
- `revisar` se pausa con `interrupt()`. Al reanudar, el nodo corre de nuevo desde el principio: no pongas antes nada que no deba repetirse.
- Pedir un cambio vuelve a `redactar`, hasta 3 veces.
- El estado se guarda en PostgreSQL; el id del audio es el `thread_id`.

## Carpetas

- `app/servicios.py`: carga `.env` y llama a Groq y OpenRouter.
- `app/grafo.py`: estado, prompts, nodos y caminos.
- `app/main.py`: endpoints de FastAPI y conexión a PostgreSQL.
- `evaluacion/`: casos inventados y el script que los evalúa con un juez.
- `tests/`: pruebas con respuestas simuladas; `conftest.py` tiene la preparación común.
- `docs/`: imágenes.

## Comandos (PowerShell, desde la raíz)

```powershell
docker compose up -d                                 # PostgreSQL, también para las pruebas
.venv\Scripts\fastapi dev app/main.py                # app en http://127.0.0.1:8000/docs
.venv\Scripts\python -m pytest                       # pruebas
.venv\Scripts\python -m evaluacion.evaluar --limite 1  # evaluación: hace llamadas reales
```

Para evaluar, seguí la skill `evaluar-borradores`.

## Decisiones

- **El juez es distinto de los modelos de la app**, para que ninguno se evalúe a sí mismo. La app usa OpenRouter; el juez, la API de Google.
- **La evaluación desactiva los reintentos ocultos de las librerías.** Con OpenRouter, `max_retries=0` no alcanza; con Google, un solo intento es `max_retries=1`. El único reintento es el nuestro, del juez, ante un 429 que no sea del límite diario.
- **La app usa un solo modelo gratuito, fijo en `MODELO`** (`app/servicios.py`). La evaluación usa el mismo.
- **Cada llamada a un modelo tiene un límite total por reloj:** 60 segundos para el de la app, con sus reintentos, y 120 para el juez. El timeout de la conexión no alcanza, porque se reinicia cuando llega algún dato.

## Reglas

- No abras, muestres ni subas `.env`. Los nombres de las variables están en `.env.example`.
- No hagas commit ni push sin que te lo pidan.
- Trabajá en una rama, nunca directo en `main`.
- Cambiá solo lo pedido. Si ves otro problema, avisá.
- Corré las pruebas después de cada cambio y mostrá el resultado.
- Las pruebas no usan servicios reales ni envían trazas, y solo tocan la base `asistente_test`.
- Los borradores no inventan datos: lo que falta va entre corchetes o se pregunta. Siempre los aprueba una persona.
