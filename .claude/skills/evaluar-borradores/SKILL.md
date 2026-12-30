---
name: evaluar-borradores
description: Evalúa la clasificación y los borradores con el juez de evaluacion/evaluar.py y compara con la corrida anterior. Usar después de cambiar un prompt o un modelo en app/grafo.py o app/servicios.py, o cuando pidan medir la calidad de los borradores.
---

# Evaluar los borradores

Hace llamadas reales con cupo diario limitado. Las pruebas comunes no miden la calidad del texto, porque simulan los modelos.

## Pasos

1. **Corré las pruebas** (`.venv\Scripts\python -m pytest`). Si fallan, no evalúes.

2. **Revisá las llamadas disponibles.** Esta consulta no usa ningún modelo ni muestra la key:

   ```powershell
   .venv\Scripts\python -c "import os, httpx; from app import servicios; r = httpx.get('https://openrouter.ai/api/v1/key', headers={'Authorization': 'Bearer ' + os.environ['OPENROUTER_API_KEY']}, timeout=15); print(r.json()['data'].get('free_model_daily_requests'))"
   ```

   `remaining` es lo que queda hoy en OpenRouter, compartido con la app. Si muestra `None`, decí que no lo informa. El límite de Google solo se ve en AI Studio: no lo supongas.

3. **Corré un caso:** `.venv\Scripts\python -m evaluacion.evaluar --limite 1`. Usa como máximo 2 llamadas a OpenRouter y 2 a Google. Si algo falla, pasá a "Si algo falla" y no sigas.

4. **Pedí permiso antes de los 12 casos.** Decí cuántas llamadas quedan y cuántas usa como máximo: 24 a OpenRouter y 24 a Google. Sin un sí explícito, terminá acá.

5. **Corré los 12:** `.venv\Scripts\python -m evaluacion.evaluar`.

6. **Compará con la corrida anterior.** Está en LangSmith, en los experimentos `borradores-<fecha>` del dataset `asistente-audios-borradores`. Si no podés verla, pedile la tabla al usuario. Si no hay una anterior, decilo y no inventes una comparación.
   - Compará solo corridas con los mismos casos: `--limite 1` contra 12 no sirve.
   - Mirá qué casos cambiaron, no solo los porcentajes: con 12, un caso mueve unos 8 puntos.
   - Fijate qué modelo respondió. La app usa siempre el de `MODELO`, en `app/servicios.py`, pero las corridas viejas usaban `openrouter/free`, que podía cambiar en cada llamada. Si los modelos no coinciden, una diferencia puede venir del modelo y no del prompt.

7. **Informá:** la tabla, los casos que fallaron con su motivo, los modelos, las llamadas usadas y si mejoró, empeoró o no se puede saber.

## Cómo leer la tabla

- **Cumple:** porcentaje sobre los casos evaluados, no sobre el total.
- **Evaluados:** casos con un sí o un no. Si son pocos, el porcentaje dice poco.
- **Sin evaluar:** no hubo una respuesta válida. **No es una mala nota** ni una buena: no la cuentes como error.
- Los casos `sin_respuesta` no tienen borrador, así que no suman en los criterios del juez.
- "Casos completos" indica que la corrida no se cortó, no que todo se haya evaluado.
- El juez también se equivoca: leé el motivo y el borrador antes de cambiar un prompt.

## Si algo falla

No repitas la corrida, no cambies de modelo ni de juez y no subas los límites por tu cuenta. Mostrá el detalle del error y proponé cómo seguir.

- **429 por minuto o por saturación:** el script ya reintentó una vez si le pasó al juez. Proponé probar más tarde.
- **429 del límite diario:** la corrida se corta sola y muestra lo hecho. Hay que esperar a que se renueve.
- **503:** el servicio está saturado o caído. No se reintenta. Proponé otro horario.
- **Tiempo vencido (60 segundos el modelo de la app, 120 el juez):** ese paso queda sin evaluar y la corrida sigue. Decí en qué paso fue.
- **Falta una key o la rechazan:** decí cuál. No abras `.env`: la completa el usuario.
