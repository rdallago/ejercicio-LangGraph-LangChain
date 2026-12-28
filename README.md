# Asistente de audios

API que recibe un audio, lo transcribe, detecta la intención del mensaje y redacta un borrador de respuesta. Una persona lo aprueba o pide cambios (hasta 3). La app no envía la respuesta a nadie: solo prepara el texto.

Es un proyecto para aprender LangGraph, en especial cómo pausar un flujo, guardarlo y reanudarlo.

## Cómo funciona

```mermaid
graph TD
    inicio([Inicio]) --> transcribir
    transcribir --> clasificar
    clasificar -->|sin respuesta o audio vacío| fin([Fin])
    clasificar -->|turno, reclamo, consulta o charla| redactar
    redactar --> revisar{{revisar: pausa}}
    revisar -->|pide un cambio| redactar
    revisar -->|aprueba o supera el tope de cambios| fin
```

El estado se guarda en PostgreSQL después de cada paso. Por eso una revisión pendiente sigue ahí aunque se reinicie la app.

## Tecnologías

| Tecnología | Para qué se usa |
|---|---|
| FastAPI | Endpoints y documentación en `/docs` |
| LangGraph | Pasos del flujo, pausa y reanudación |
| LangChain (`langchain-openrouter`) | Conexión con el modelo de lenguaje |
| Groq (`whisper-large-v3`) | Transcripción del audio |
| OpenRouter | Clasificación y redacción, con modelos gratuitos |
| PostgreSQL | Guarda el estado de cada audio |
| Docker Compose | Levanta PostgreSQL |

## Privacidad

- **Los audios se envían a Groq** para transcribirlos.
- **El texto se envía a OpenRouter**: la transcripción, los borradores y los cambios pedidos.
- La app borra el archivo de audio al terminar de procesarlo. La transcripción y los borradores quedan en PostgreSQL.

No uses audios con datos sensibles sin revisar antes las políticas de esos servicios.

## Requisitos

- Windows con Python (probado con 3.14)
- Docker Desktop
- Una key de [Groq](https://console.groq.com/keys) y otra de [OpenRouter](https://openrouter.ai/keys)

## Instalación en Windows

En PowerShell, desde la carpeta del proyecto:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Abrí `.env`, completá las dos keys y cambiá la contraseña de PostgreSQL en `POSTGRES_PASSWORD` y en `DATABASE_URL`. Después:

```powershell
docker compose up -d
.venv\Scripts\fastapi dev app/main.py
```

## Cómo probarlo

1. Abrí <http://127.0.0.1:8000/docs>.
2. En `POST /audios`, tocá **Try it out**, elegí un audio y ejecutá. Copiá el `id` de la respuesta.
3. Si el estado es `esperando_revision`, usá ese `id` en `POST /audios/{id}/revision`:
   - Para pedir un cambio: `{"aprobado": false, "cambio": "Hacelo más corto"}`
   - Para aprobar: `{"aprobado": true}`
4. Consultá el resultado con `GET /audios/{id}`.

## Endpoints

| Endpoint | Qué hace |
|---|---|
| `POST /audios` | Recibe un audio de hasta 25 MB y lo procesa hasta la pausa o el final |
| `GET /audios/{id}` | Muestra el estado, la transcripción y el borrador |
| `POST /audios/{id}/revision` | Aprueba el borrador o pide un cambio |
| `POST /audios/{id}/reintentar` | Continúa un audio que falló después de transcribirse |

Formatos: ogg, opus, oga, mp3, m4a, mp4, wav, webm, flac, mpeg y mpga.

Estados: `en_curso`, `esperando_revision`, `aprobado`, `tope_de_cambios`, `sin_respuesta`, `audio_vacio` y `fallo`.

## Ver las ejecuciones en LangSmith (opcional)

En `.env`, poné `LANGSMITH_TRACING=true`, completá `LANGSMITH_API_KEY` y reiniciá la app. En [LangSmith](https://smith.langchain.com), el proyecto `asistente-audios` muestra cada ejecución: los pasos del grafo, la transcripción, las llamadas al modelo, cuánto tardó cada uno y los errores. Cada revisión aparece como una ejecución nueva.

**Las transcripciones, los borradores y los cambios pedidos se envían a LangSmith.** El archivo de audio no. Para ocultar las entradas y salidas de cada paso, agregá `LANGSMITH_HIDE_INPUTS=true` y `LANGSMITH_HIDE_OUTPUTS=true`.

Esas opciones no ocultan todo: los mensajes de error se envían igual, y la pausa de `revisar` se registra como un error que incluye el borrador. Si ningún texto puede salir, dejá `LANGSMITH_TRACING=false`.

## Pruebas

Con PostgreSQL corriendo (`docker compose up -d`):

```powershell
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m pytest
```

No llaman a Groq ni a OpenRouter: sus respuestas están simuladas. Usan una base separada, `asistente_test`, que se crea sola, y se detienen si la conexión apunta a otra. En GitHub corren en cada Pull Request y en cada push a `main`.

## Evaluar los borradores

Un modelo gratuito hace de juez sobre 12 mensajes inventados ([evaluacion/casos.json](evaluacion/casos.json)). Necesita las keys de OpenRouter y LangSmith en `.env`; no usa Groq ni PostgreSQL.

```powershell
.venv\Scripts\python -m evaluacion.evaluar --limite 3
```

Sin `--limite` usa los 12 casos. Hace hasta 3 llamadas por caso, y la cuenta gratuita de OpenRouter permite 50 por día, compartidas con la app. Si se agotan, termina y conserva lo hecho.

- `intencion_correcta` se compara en el código, sin juez.
- `no_inventa_datos`, `no_promete` y `rol_correcto` los decide el juez, con un motivo. Si contesta algo inválido, el criterio queda "sin evaluar".

Los resultados se ven en la consola y en LangSmith, en el dataset `asistente-audios-borradores`. El juez también se puede equivocar: conviene leer los motivos. Se corre a mano; GitHub Actions solo corre las pruebas, con respuestas simuladas.

## Límites conocidos

- **No tiene login:** cualquiera que acceda a la API puede usarla. Está pensada para correr en tu computadora.
- **Un solo proceso:** el control de pedidos simultáneos vive en memoria y no funciona con varios workers.
- **Demoras:** el modelo gratuito puede tardar o fallar. Si falla, se puede reintentar.
- **Audios en silencio:** pueden transcribirse como una frase inventada, por ejemplo "Gracias.". Hay un filtro que descarta los silencios más claros, pero el ruido sin voz puede pasar igual. Por eso una persona revisa cada borrador.
