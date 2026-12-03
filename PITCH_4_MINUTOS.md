# Guion de exposición — máximo 4 minutos

**Título:** Presupuesto Inteligente MX: alerta y análisis del gasto público.
**Categoría:** Presupuesto · Datos oficiales de SHCP / datos.gob.mx.

## 0:00–0:40 | Problema y utilidad

“Elegimos la categoría Presupuesto y utilizamos el avance del gasto del PEF 2026, con 167,593 registros y 38 columnas. El problema es que los datos abiertos son difíciles de interpretar y revisar exhaustivamente. Queremos que la ciudadanía consulte los recursos de su entidad y que los funcionarios puedan priorizar la revisión de partidas que presentan señales de rezago respecto a su programación.”

## 0:40–1:25 | Datos y modelo

“Limpiamos el CSV con Pandas, verificamos nulos y duplicados y seleccionamos 111,990 registros evaluables. Usamos cuatro montos originales, cambios derivados y variables como ramo, programa, función y entidad; 17 en total. El objetivo es clasificar si el pago fue menor al 80 por ciento de lo programado para el periodo. Este umbral es académico. Entrenamos HistGradientBoostingClassifier en scikit-learn y reservamos entidades completas para probarlo. Obtuvo 88.37% de exactitud en 15,128 registros, superior al 80% solicitado. El modelo se exportó en un archivo .pkl.”

## 1:25–2:10 | Dashboard (demostración)

Abrir **¿En qué se gasta el dinero?**, seleccionar Sinaloa. Mostrar dinero previsto, dinero pagado, diferencia y porcentaje pagado. El filtro produce 3,716 registros. Presionar **Explicarme estas cifras con IA** para demostrar que el asistente explica los datos filtrados. Si hay tiempo, abrir **Consulta tu estado** y mostrar la búsqueda por concepto del gasto.

## 2:10–3:15 | Radar y Groq

Abrir **Revisar con IA**. El caso predeterminado es una partida real de Sinaloa:
- Ramo: Instituto Mexicano del Seguro Social.
- Programa: Servicios de atención a la salud.
- Partida #4797: Medicinas y productos farmacéuticos.
- Programado del periodo: 1,125,992,524.
- Pago observado: 705,348,589.5 (aprox. 62.64% de la programación).
- Probabilidad estimada de rezago: 89.09%, clase de seguimiento prioritario.

“Los montos programados y las categorías son las entradas; el monto pagado solamente permite contrastar el resultado real. Sinaloa fue una entidad reservada para prueba. La alerta no significa que faltaron medicamentos ni que hubo corrupción. Invita a verificar el calendario y la ejecución.”

Seleccionar **Funcionarios públicos** y presionar **Generar recomendaciones con IA** (haber configurado la clave y probado la conexión antes de exponer). Leer las propuestas que aparezcan: diagnóstico, acciones e indicador verificable. Cambiar a **Ciudadanía** si el tiempo permite. Si falla Groq, mostrar la orientación local y decir claramente que no fue generada por IA.

## 3:15–4:00 | Impacto, evidencia y cierre

Abrir **Cómo funciona**, mostrar el 88.37% y abrir los detalles técnicos de la evaluación. “El sistema hace accesibles los datos y permite dirigir revisiones con evidencia. El archivo no incluye fechas de trimestre ni años históricos; por eso no afirmamos que prediga el futuro. Para usarlo operativamente necesitaríamos entrenar y evaluar con más cortes. Nuestra propuesta busca mejorar el seguimiento presupuestal y la comunicación con la ciudadanía.”

## Preguntas que puede hacer la maestra

- **¿Por qué no usaste el monto pagado para predecir?** Porque define la etiqueta. Incluirlo como entrada permitiría reconstruir el objetivo directamente, generando fuga de información.
- **¿De dónde sale el 80%?** Es el criterio de alerta por partida, elegido como referencia académica; no es una obligación normativa. Es distinto del 80% de exactitud exigido por la rúbrica.
- **¿Por qué usaste HistGradientBoosting y no Random Forest?** La rúbrica permite elegir el algoritmo. El modelo combina árboles para capturar relaciones no lineales y atributos categóricos. La evaluación se realizó fuera del entrenamiento.
- **¿Por qué no pronosticas el siguiente trimestre?** El archivo no contiene identificador de trimestre/mes ni serie histórica. No es posible validar temporalmente con estos datos.
- **¿Qué información útil obtiene la ciudadanía?** Montos por entidad y programa, brechas, porcentajes, descargas y preguntas de seguimiento basadas en hechos.
- **¿Qué acciones toma el gobierno?** Revisar calendarios, expedientes y ajustes de las partidas con señal, asignar responsables genéricos y medir avance. La decisión requiere validación humana.

## Antes de exponer

- Ejecutar la aplicación o abrir la URL desplegada.
- Probar Groq con la clave válida y verificar que la app indique un informe real generado por Groq.
- Guardar enlaces a GitHub y Streamlit Cloud (pendientes de publicación).
- Capturar la terminal con la salida de entrenamiento y una captura de la recomendación real de Groq.
- Practicar una vez con cronómetro, priorizando el caso de Sinaloa.
