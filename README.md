# Godot Docs AI — Asistente local con RAG

Asistente de consola que responde preguntas sobre Godot Engine usando
exclusivamente la documentación oficial, mediante recuperación aumentada
(RAG) sobre una base de datos vectorial local (ChromaDB) y un modelo de
lenguaje servido por Ollama.

## Archivos del proyecto

- `godot_docs_ai.py` — script principal (configuración, indexado, búsqueda y chat).
- `system_prompt.txt` — instrucciones del "profesor" Godot Professor AI.
- `requirements.txt` — dependencias de Python.
- `config.txt` — se genera automáticamente la primera vez que ejecutas el script (idioma, puerto de Ollama, modelo).
- Un archivo `.zip` con la documentación de Godot (ver más abajo).

## Requisitos previos

1. Python 3.10 o superior.
2. [Ollama](https://ollama.com) instalado y, opcionalmente, ya en ejecución.
3. Instalar las dependencias:

   ```bash
   pip install -r requirements.txt
   ```

## El ZIP de la documentación

El script busca automáticamente, en la misma carpeta donde se ejecuta, un
archivo `.zip` cuyo nombre contenga la palabra **"godot"** (sin distinguir
mayúsculas/minúsculas). No es necesario que el nombre sea exactamente
`godot-docs-master.zip`; sirven nombres como:

- `godot-docs-master.zip`
- `Godot_Docs_4.3.zip`
- `mis-apuntes-godot.zip`

Si existe un archivo llamado exactamente `godot-docs-master.zip`, ese se
usará con prioridad. Si hay varios ZIP que contienen "godot" en el nombre,
se usará el primero en orden alfabético y se te avisará por consola.

Puedes descargar la documentación oficial de Godot, por ejemplo, desde el
repositorio `godot-docs` en GitHub (botón "Code" → "Download ZIP"), y
colocar el `.zip` descargado en la carpeta del proyecto sin necesidad de
renombrarlo.

El script soporta archivos `.txt`, `.md`, `.html`/`.htm` y `.rst` dentro
del ZIP (la documentación oficial de Godot usa mayoritariamente `.rst`).

## Primer uso

1. Coloca el ZIP de la documentación de Godot en la carpeta del proyecto.
2. Ejecuta:

   ```bash
   python godot_docs_ai.py
   ```

3. La primera vez se te pedirá:
   - Idioma de la interfaz (español, inglés, francés o ruso arcaico).
   - Puerto donde escucha Ollama (por defecto `11434`).
   - Modelo de Ollama a usar (puedes elegir uno de la lista o escribir el nombre de cualquier otro modelo instalado, p. ej. `llama3.2`, `qwen2.5`, `mistral`...).

   Estos ajustes se guardan en `config.txt`, así que no se te volverán a
   pedir en próximas ejecuciones (puedes editar ese archivo a mano si
   quieres cambiarlos).

4. El script extraerá el ZIP, leerá los archivos de documentación, los
   dividirá en fragmentos (chunks) y construirá el índice vectorial en
   `./godot_db`. Esto solo ocurre una vez; en ejecuciones posteriores se
   reutiliza la base de datos ya creada.

5. Cuando el asistente esté listo, simplemente escribe tu pregunta sobre
   Godot. Escribe `exit`, `quit` o `salir` para terminar.

## Comportamiento del asistente

El asistente (definido en `system_prompt.txt`) actúa como un profesor
universitario experto en Godot que responde únicamente a partir de la
documentación recuperada, explica paso a paso, da ejemplos en C# cuando
es posible, comenta ventajas/inconvenientes entre soluciones alternativas
y explica los errores típicos de Godot (qué son, por qué ocurren y cómo
solucionarlos). Si la documentación recuperada no contiene la respuesta,
lo indicará explícitamente en lugar de inventar información.

## Notas

- Si Ollama no está corriendo al iniciar el script, se te avisará pero
  podrás continuar; las preguntas fallarán hasta que Ollama esté activo.
- Para reindexar desde cero, borra la carpeta `./godot_db` (y opcionalmente
  `./docs` si quieres forzar también una nueva extracción del ZIP).
