# Presupuesto Inteligente MX

> Sistema de alerta y análisis de pagos del presupuesto público de México con Machine Learning e IA generativa. Proyecto académico independiente, categoría **Presupuesto**.

## ¿Qué problema resuelve?

El PEF tiene cientos de miles de partidas; revisar manualmente todas para detectar diferencias entre la programación y los pagos es difícil. La herramienta combina un observatorio ciudadano (datos reales y filtros) con un radar predictivo por partida y un asistente de recomendaciones. Una alerta **sirve para priorizar una revisión**, no para declarar una irregularidad ni para autorizar cambios de presupuesto.

- **Ciudadanía:** localizar su entidad y programa, consultar montos, descargar datos y formular preguntas documentadas.
- **Funcionarios públicos:** seleccionar partidas para verificar calendarios, compromisos, comprobantes y metas físicas; preparar acciones de seguimiento.
- **Impacto esperado:** mejorar la accesibilidad de los datos y el seguimiento de la ejecución. El archivo no mide resultados sociales; el impacto es una propuesta, no un resultado comprobado.

## Identidad visual

Edición ciudadana e institucional: fondo crema, guinda, verde y detalles dorados; encabezado editorial, tarjetas de datos y gráficas claras. La portada ofrece dos accesos funcionales: consulta para ciudadanía y radar para servidores públicos. La identidad gráfica es original, sin logotipos gubernamentales oficiales. El sitio está identificado como proyecto académico independiente.

La hoja de estilos está en `assets/portal.css` y los colores generales en `.streamlit/config.toml`. Esta edición conserva los datos, el modelo y su exactitud de 88.37%. Se renovaron las pantallas, las etiquetas y las explicaciones para que cualquier persona las entienda. Se amplió Groq al resumen de inicio y de consulta por estado.

## Navegación sencilla

- **¿En qué se gasta el dinero?** Consulta filtros, cuatro cifras básicas, explicación breve y botón para explicar los datos con IA.
- **Consulta tu estado:** compara instituciones y programas y busca conceptos del gasto; permite descargar la información.
- **Revisar con IA:** selecciona un caso real, observa cuánto se pagó y la señal estimada por el modelo; genera recomendaciones para ciudadanía o funcionarios.
- **Cómo funciona:** definiciones, fuente, resultados verificables, detalles técnicos y límites del modelo.

La revisión con IA trabaja con los valores originales de cada registro. Elimina los controles de modificación manual de montos; esto evita confundir a los lectores con datos que no provienen de la fuente oficial. Se conserva la clasificación y la separación entre pago observado y señal estimada.

## Inicio rápido (Windows, VS Code)

1. Descomprime el ZIP en una carpeta local fuera de OneDrive, por ejemplo `C:\Proyectos_ISOF\presupuesto_inteligente`.
2. Abre esa carpeta en VS Code. Se recomienda **Python 3.12**. Abre Terminal → New Terminal y ejecuta:

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
~~~

Si usas macOS o Linux:

~~~bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
~~~

La terminal muestra la URL local (normalmente http://localhost:8501). También puedes abrir `INICIAR.bat` en Windows: instala dependencias en el entorno virtual y ejecuta la app. Para cerrar, usa Ctrl+C en la terminal.

**El modelo ya está entrenado y el CSV optimizado incluido.** No necesitas volver a entrenar para ejecutar la app.

## Configurar Groq (necesario para la recomendación generativa real)

1. Crea/inicia sesión en [Groq Console](https://console.groq.com/keys), crea una API Key.
2. En la carpeta `.streamlit` copia `secrets.toml.example` como `secrets.toml`.
3. Cambia el valor por tu propia clave, sin modificar el nombre:

~~~toml
GROQ_API_KEY = "TU_CLAVE_REAL"
~~~

4. Reinicia Streamlit. En el inicio o en **Consulta tu estado**, presiona **Explicarme estas cifras con IA**. En **Revisar con IA**, selecciona un concepto real y presiona **Generar recomendaciones con IA**.
5. Si no hay clave o hay error de API, puedes abrir **Ver orientación rápida sin IA**. El modelo sigue funcionando.

El módulo obtiene los modelos activos mediante `client.models.list()`, filtra modelos no conversacionales y prueba alternativas. No se fija un ID concreto que pueda dejar de existir. Las pruebas verifican el flujo de API sin consumir una clave real. Se envía a Groq solo el resumen filtrado o la información del registro seleccionado y la estimación del modelo, no el CSV completo. Nunca se imprime ni se almacena la clave en el repositorio.

## Actualizar una aplicación existente en GitHub

Si ya publicaste una versión anterior, no necesitas crear un repositorio nuevo. Extrae esta versión en una carpeta temporal y copia los archivos modificados sobre la carpeta de tu repositorio existente: `app.py`, `analisis.py`, `assets/portal.css`, `requirements.txt`, `README.md`, `PITCH_4_MINUTOS.md`, `tests/test_proyecto.py` y `evidencias/resultado_pruebas.txt`. Conserva tu carpeta .git, tu entorno .venv y el archivo privado .streamlit/secrets.toml.

Prueba en local con Python 3.12. Luego ejecuta en tu repositorio:

~~~bash
git add app.py analisis.py assets/portal.css requirements.txt README.md PITCH_4_MINUTOS.md tests/test_proyecto.py evidencias/resultado_pruebas.txt
git status
git commit -m "Interfaz ciudadana clara y asistente IA"
git push
~~~

Streamlit Cloud normalmente vuelve a cargar los cambios de la rama publicada. Conserva los secretos ya configurados y verifica las dos opciones de generación de IA después de actualizar.

## Publicar en GitHub + Streamlit Community Cloud

**No subas el CSV original de 105 MiB ni `secrets.toml`.** El archivo original mide 110,669,994 bytes; se incluye el derivado comprimido de ~4.4 MiB y el modelo de ~469 KiB. En tu computadora, conserva el original aparte.

1. Crea un repositorio vacío en [GitHub](https://github.com/new), por ejemplo `presupuesto-inteligente-mx`.
2. Abre la carpeta que contiene `app.py` y ejecuta con Git instalado (reemplaza TU_USUARIO):

~~~bash
git init
git add .
git status
git commit -m "Proyecto final: Presupuesto Inteligente MX"
git branch -M main
git remote add origin https://github.com/TU_USUARIO/presupuesto-inteligente-mx.git
git push -u origin main
~~~

Antes de `git commit`, revisa que no aparezcan la clave privada, el CSV original ni el entorno .venv. El `.gitignore` incluido los excluye. Si el repositorio no está vacío, sigue las instrucciones de GitHub para resolverlo sin sobrescribir archivos ajenos.

3. Entra a [Streamlit Community Cloud](https://share.streamlit.io/), conecta tu GitHub y selecciona la opción de crear/desplegar una app desde el repositorio.
4. Escoge el repositorio, rama `main`, ruta `app.py` y Python 3.12. En ajustes avanzados / secretos pega el TOML con GROQ_API_KEY. No pegues la clave en el código.
5. Despliega; cuando cargue, prueba filtros, radar y Groq con una partida real. Guarda el enlace público y el enlace del repositorio para tu entrega.

La publicación y la llamada real a Groq quedan pendientes de tu cuenta; no se incluyen credenciales ni se afirma que la app esté publicada.

## Método y resultados reproducibles

**Fuente oficial:** Secretaría de Hacienda y Crédito Público, [Presupuesto de Egresos de la Federación (Avance del gasto por trimestre), recurso 2026](https://www.datos.gob.mx/dataset/presupuesto_egresos_federacion_avance_gasto_trimestre/resource/92911c98-8886-480a-91be-e1a95ecec456). Licencia de datos: CC BY 4.0. Archivo fuente entregado: `PEF_avance_gasto.csv`. El portal indica frecuencia trimestral; los datos del archivo no identifican el trimestre ni la unidad monetaria de cada fila. No se deduce una fecha de corte a partir de los montos.

### Preparación

- 167,593 filas × 38 columnas, solo ciclo 2026.
- 0 nulos y 0 duplicados exactos detectados. Hay 32 estados y dos categorías geográficas adicionales.
- Se conservan 167,593 registros para el análisis y 23 columnas fuente pertinentes, con identificadores y etiquetas auxiliares; el archivo procesado no sustituye al original completo.
- Para ML se usan 111,990 partidas con monto modificado del periodo positivo y pago no negativo. Las 55,603 restantes quedan en el dashboard descriptivo (incluidos ajustes contables), pero no se clasifican con esta regla.
- Objetivo y = 1 si `monto_pagado < 0.80 * monto_modificado_mensual`, y = 0 en otro caso. El 80% es un umbral académico transparente, **no** obligación legal. Se observan 47,662 señales entre las partidas elegibles (42.56%).

### Variables X (17)

| Tipo | Variables |
|---|---|
| Cuatro montos originales | monto_aprobado, monto_modificado, monto_aprobado_mensual, monto_modificado_mensual |
| Dos derivadas | variación anual y cambio en programación del periodo, log-transformados con signo |
| Once categóricas | desc_ramo, desc_gpo_funcional, desc_funcion, desc_capitulo, desc_tipogasto, desc_ff, entidad_federativa, id_modalidad, id_partida_especifica, id_pp, id_ur |

**No se usa monto_pagado como predictor.** El modelo aprende patrones entre variables de programación/contexto y el resultado observado. Las entradas categóricas pasan por OrdinalEncoder (categorías infrecuentes agrupadas; desconocidas admitidas). HistGradientBoostingClassifier modela combinaciones no lineales.

### Validación

GroupShuffleSplit retiene 7 grupos geográficos completos (Colima, Jalisco, Oaxaca, Quintana Roo, Sinaloa, Sonora y No Distribuible Geográficamente) sin mezclarlos con entrenamiento. Aproximadamente 20% de grupos, 13.5% de registros elegibles. La distribución no es temporal.

| Indicador | Resultado |
|---|---:|
| Entrenamiento | 96,862 filas |
| Prueba | 15,128 filas |
| Accuracy (exactitud) | 88.37% |
| Exactitud balanceada | 88.48% |
| Recall de rezago | 89.52% |
| Precisión positiva (precision) | 85.25% |
| F1 de rezago | 87.33% |
| ROC-AUC | 0.953 |
| Baseline mayoritaria | 55.24% |

Matriz de confusión (filas = real, columnas = predicción): [[7307, 1049], [710, 6062]]. 13,369 aciertos de 15,128. Métricas completas en `modelos/metricas.json`.

### Limitaciones

- Al existir solo una foto de 2026 sin fecha del periodo, la clasificación es una estimación transversal; no es un pronóstico comprobado para meses o años futuros. Las cifras modificadas podrían reflejar ajustes simultáneos a los pagos.
- Una brecha no implica por sí sola atraso administrativo, subejercicio jurídico, corrupción, falta de servicios ni dinero perdido. Consultar calendario, compromisos, metas, ajustes y documentación.
- El valor de predict_proba es la confianza estimada del clasificador, no una probabilidad calibrada.
- Escenarios fuera del rango de entrenamiento son exploratorios. El modelo requiere validación prospectiva con varios cortes antes de uso operativo.
- Los montos agregados corresponden a la suma de las filas incluidas en el archivo, no a una certificación del gasto nacional. El formato de unidad se conserva; validar con el diccionario antes de asumir pesos.

## Reentrenamiento opcional

Coloca tu CSV original en la carpeta del proyecto (ya ignorado por Git) o pasa una ruta absoluta:

~~~powershell
.\.venv\Scripts\python.exe entrenar.py --csv "PEF_avance_gasto.csv"
~~~

El programa crea nuevamente `data/presupuesto.csv.gz`, `modelos/modelo_presupuesto.pkl`, `modelos/metricas.json`. Puede tardar un poco. Los resultados se reprodujeron con las versiones de requirements.txt (en particular scikit-learn 1.8.0). Si usas un CSV distinto, vuelve a comprobar el desempeño y actualiza la documentación.

## Pruebas

~~~powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
~~~

Se probaron la carga y sumas de los datos, evaluación independiente, invariancia al pago (sin fuga directa), rechazo a montos no evaluables, selección dinámica de Groq con cliente de prueba y navegación/interacción de las cuatro pantallas Streamlit. Se verificó además el nuevo asistente del inicio y que cambie su contexto al cambiar filtros o audiencia. Las pruebas no necesitan una clave Groq (no configurar la clave antes de correr la prueba de interfaz). Consulta `evidencias/resultado_pruebas.txt`.

## Archivos

- `app.py` — aplicación Streamlit, interfaz y gráficos.
- `assets/portal.css` — identidad visual cívica e institucional.
- `entrenar.py` — limpieza, entrenamiento, evaluación y exportación.
- `analisis.py` — agregaciones, inferencia, orientación local y Groq.
- `data/presupuesto.csv.gz` — datos derivados comprimidos, CSV.
- `modelos/modelo_presupuesto.pkl` — pipeline entrenado, carga únicamente de fuente confiable.
- `modelos/metricas.json` — resultados y huella SHA-256 del CSV original.
- `.streamlit/config.toml` — tema y configuración.
- `.streamlit/secrets.toml.example` — plantilla sin credencial real.
- `tests/test_proyecto.py` — pruebas.
- `PITCH_4_MINUTOS.md` — guion y demo para la maestra.
- `INICIAR.bat` — inicio local (Windows).
