# Piloto de mantenimiento para Flex

El piloto evaluó alertas de paro por grupo de equipo, estimaciones de duración al inicio del paro y sugerencias de categoría al cierre de un ticket. En la simulación retrospectiva, la configuración selectiva de alertas acertó **70 de 189 avisos** y cubrió **211 de 1,409 paros elegibles**. Para decidir si conviene probarla en planta, Flex necesita conocer tanto la carga de falsas alertas como los paros que quedarían sin aviso.

## Alcance y requerimientos

| Necesidad documentada en el proyecto | Entrada disponible al decidir | Salida del piloto |
| --- | --- | --- |
| Priorizar la revisión preventiva diaria | Historial de aperturas previo a las 07:00 y cierres disponibles a esa hora | Hasta cinco grupos `Equipo` en riesgo de registrar un paro en las siguientes 24 horas. Se excluyen grupos con un paro abierto. |
| Orientar la atención al inicio de un paro | Etiqueta `Equipo` y momento de apertura | Duración estimada en horas para un intervalo individual. |
| Ayudar a clasificar el trabajo efectuado | Descripción de cierre, columna Q | Sugerencia de dispositivo para revisión humana según el catálogo derivado de la columna AB. |

Queda por confirmar con Flex si las 07:00 y el cupo de cinco revisiones se ajustan a la operación, quién atendería las alertas, qué costo tienen las falsas alertas y las omisiones, cómo identificar cada activo y sus horas de operación, y qué reglas aplicar a tickets con varios dispositivos o acciones. El 35% de precisión es un criterio experimental para elegir un umbral. La aceptación operativa y los acuerdos con el socio requieren evidencia de la revisión con Flex.

## Metodología y reproducción

1. Se definieron la unidad de observación, la variable objetivo y el momento en que se haría cada predicción.
2. Se perfilaron las fuentes en el notebook. Cada tarea aplica sus propias reglas de calidad, registra exclusiones y conserva los campos de auditoría necesarios. [Análisis exploratorio](../EDA_mantenimiento.ipynb)
3. Para alertas y duración se entrenó con datos anteriores a cada corte y se evaluó en periodos posteriores. Para tickets se agruparon registros relacionados por identificador o texto normalizado antes de separar desarrollo y reserva. El procesamiento aprendido, como la representación TF‑IDF, se ajusta con el entrenamiento.
4. Se compararon modelos bajo los mismos cortes de cada tarea y se interpretaron los resultados de reserva. El refinamiento de alertas reutilizó una reserva histórica y las versiones de tickets comparten datos de experimentos previos. La evaluación prospectiva con registros nuevos está pendiente.

El código, el notebook y los archivos de configuración se versionan en Git. Las pruebas automatizadas están en `tests/`. Los modelos, las predicciones y los informes generados se escriben en carpetas excluidas de Git. El README incluye los comandos tanto para repetir los experimentos como para construir el PDF de validación de tickets y duración. [Instrucciones de ejecución](../README.md#entrega-de-validación-reproducible)

## Datos, almacenamiento y big data

| Conjunto | Fuente y tamaño | Unidad, claves y manejo |
| --- | --- | --- |
| Tickets | Hoja `Data` de `Clasificacion de Tickets 2021.xlsm`, 11,150 filas | Una fila de origen por registro de solicitud. `Number` permite identificar registros relacionados. Se conserva `fila_origen` para auditoría y se agrupa también por texto normalizado al separar los conjuntos de clasificación. |
| Paros | Hoja `2024` de `Resumen Downtime Current.xlsx`, 10,167 filas | Un intervalo registrado por fila. `Ticket` permite una vinculación cuando es válido y puede repetirse en varios intervalos. Para alertas se consolida por `Equipo` e instante de apertura. Para duración se audita cada fila y se comprueban inicio, fin y duración. |
| Panel y resultados | Particiones y salidas generadas por cada script | En alertas, una fila por fecha de emisión y etiqueta de equipo. En clasificación y duración se exportan particiones y métricas. Los informes JSON y CSV conservan cortes, exclusiones y resultados por corrida. |

Los dos libros suman aproximadamente 15 MB y se procesan por lotes en una sola máquina con Python. El piloto utiliza dos extractos tabulares históricos y carece de una fuente continua de telemetría. El tamaño, la variedad y la frecuencia observados permiten el almacenamiento en archivos y el procesamiento local. Una arquitectura distribuida de big data no se justifica para este alcance. Las limitaciones de calidad, etiquetas y vinculación sí afectan el análisis. [NIST, definiciones de big data](https://doi.org/10.6028/NIST.SP.1500-1r2)

Si Flex decide operar el piloto en la nube, el diseño propuesto conserva las entregas originales en almacenamiento privado de objetos por fecha de recepción. Un proceso por lotes valida el esquema y genera datos preparados en una ruta por fuente y fecha. Las tablas de tickets y paros mantienen su unidad y sus claves por separado. Las salidas y artefactos del modelo se identifican por corrida con versión del código, corte y métricas. El acceso a originales se limita al personal autorizado y la consulta operativa puede usar las salidas aprobadas. El piloto ejecutado almacena archivos en local. La ejecución programada y el despliegue en nube quedan fuera de la evidencia actual.

## Benchmark de regresión logística

El benchmark estadístico se construyó para **alertas**. Cada ejemplo corresponde a una etiqueta `Equipo` en una emisión de las 07:00. El objetivo vale 1 si se abre al menos un paro elegible después de la emisión y hasta las 07:00 siguientes, inclusive. Los motivos objetivo son mantenimiento correctivo y falla de mantenimiento durante un cambio de modelo. Se excluyen las ventanas con un paro ya abierto.

1. Se incluyeron 73 etiquetas con al menos cinco aperturas durante los primeros 90 días. Para cada emisión se calcularon los conteos de aperturas previas en 7, 30 y 90 días, las horas desde la última apertura con tope de 90 días y la codificación cíclica del día de la semana.
2. En cada corte se ajustó, solo con entrenamiento, una codificación one-hot de `Equipo` y una estandarización de las variables numéricas. Se entrenó `LogisticRegression(max_iter=500)` y se usó el puntaje de la clase positiva para ordenar las alertas. La frecuencia histórica por etiqueta funcionó como referencia adicional y como desempate antes del orden por etiqueta.
3. Las dos ventanas de validación comenzaron en noviembre de 2025 y febrero de 2026. Para cada ajuste se usaron ejemplos cuyo horizonte había terminado antes del corte. La reserva comenzó el 1 de mayo de 2026 e incluyó 113 emisiones. Con hasta cinco alertas diarias, la logística obtuvo **22.1%** de precisión media de validación y **28.5%** en la reserva, con **161 aciertos de 565 alertas**. [Implementación](../predecir_paros.py)

## Evaluación y refinamiento

| Tarea | Qué se midió y por qué | Resultado e interpretación |
| --- | --- | --- |
| Alertas | Precisión entre avisos emitidos, paros cubiertos entre los elegibles y horas de anticipación al primer paro acertado. Estas métricas describen carga de revisión, alcance y margen de respuesta. | La combinación de tres modelos mejoró la precisión media de validación de 22.1% a 25.2% frente a la logística. En reserva obtuvo 28.3%, frente a 28.5% del benchmark. La política selectiva con árboles dio 37.0%, con 119 falsas alertas y 8.3 h de anticipación mediana entre los aciertos. Cubrió 15.0% de los paros elegibles. |
| Duración | MAE en minutos para interpretar el error típico en unidades operativas, percentil 90 del error absoluto para los casos difíciles y sesgo para detectar subestimación. | La mediana por `Equipo` obtuvo 47.8 min de MAE en reserva frente a 48.1 min de la mediana global. El percentil 90 fue 90.2 min y la estimación subestimó 27.4 min en promedio. La mejora media es pequeña. |
| Tickets | F1 macro para dar el mismo peso a todas las clases incluidas, y cobertura para medir cuántos textos reservados pertenecen al catálogo evaluado. | En la búsqueda agrupada, el F1 macro medio pasó de 0.5526 a 0.5542, y bajó de 0.5526 a 0.5476 en reserva. El catálogo cubrió 646 de 950 textos reservados. La mejora de validación no se sostuvo. [Experimento de optimización](../README.md#resultado-actual) |

En el piloto de alertas, la validación con cortes cronológicos sigue el principio de evaluar con orígenes posteriores al entrenamiento. En la reserva, 761 de 8,209 ventanas elegibles tuvieron al menos un paro, por lo que se priorizó medir el equilibrio entre aciertos y cobertura. En una corrida futura con datos nuevos se propone comparar las políticas ya fijadas con el mismo cupo diario y reportar también la curva precisión–recobrado sobre las ventanas elegibles. [Hyndman y Athanasopoulos, validación temporal](https://otexts.com/fpp3/toolbox.html#time-series-cross-validation) · [Saito y Rehmsmeier, evaluación con clases desbalanceadas](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0118432)

## Decisión sobre deep learning

No se entrenó una red neuronal profunda en este piloto. Los dos libros son históricos administrativos. Para alertas, la evidencia disponible consiste en eventos por etiqueta de grupo, con ventanas solapadas de historial y sin horas de operación ni telemetría continua por activo. Para tickets, solo 5,222 filas contienen tanto descripción de cierre como etiqueta. Tras la limpieza y los filtros del catálogo quedan 2,593 textos de entrenamiento para 34 categorías y también hay descripciones ambiguas. Estas restricciones reducen la información disponible para aprender y comprobar una mejora fuera de muestra.

Se priorizaron modelos que se pueden contrastar con la información disponible: regresión logística y árboles para alertas, una mediana por grupo para duración y TF‑IDF con SVM lineal para tickets. La literatura muestra que los árboles son competitivos en muchos problemas tabulares de tamaño medio. Si se obtienen series por activo o más tickets con etiquetas revisadas, se podrá comparar una red con los mismos cortes y métricas. En la rúbrica, el uso de arquitecturas profundas queda como **No** mientras el módulo no confirme la excepción. [Grinsztajn, Oyallon y Varoquaux, NeurIPS 2022](https://arxiv.org/abs/2207.08815)

## Revisión de indicadores

El estado **No** incluye evidencia parcial o confirmaciones pendientes. El estado **Sí** se refiere a evidencia observable en la copia revisada del repositorio.

| Rubro | Indicador | ¿Se observa? | Evidencia o pendiente |
| --- | --- | --- | --- |
| Metodología | Levantamiento completo y correcto de requerimientos | No | El alcance técnico está descrito. Falta validar requisitos y criterios de aceptación con Flex. |
| Metodología | Aplicación correcta de la metodología | Sí | Se documentan el objetivo, preparación, particiones, comparación y revisión del resultado. |
| Metodología | Comunicación clara y efectiva con el socio formador | No | Se preparó el reporte para Flex. Falta evidencia del intercambio y los acuerdos con el socio. |
| Documentación | Documentación clara y completa del proceso | Sí | El reporte, el notebook y las instrucciones cubren el flujo técnico del piloto. |
| Documentación | Repositorio bien estructurado y conforme a estándares | Sí | La copia revisada tiene README, dependencias, fuentes, scripts y pruebas. `.gitignore` excluye artefactos y entornos generados. |
| Datos | Decisión justificada sobre el uso de big data | Sí | Se documentan escala, fuentes y procesamiento por lotes en una máquina. |
| Datos | Diseño de almacenamiento y manejo adecuado al reto | Sí | Se describen unidades, claves, flujos y un diseño de almacenamiento para un eventual despliegue. |
| Modelo | Selección de un modelo adecuado | Sí | Cada tarea tiene un objetivo definido, un modelo y resultados de comparación. |
| Modelo | Uso de arquitecturas de deep learning del estado del arte | No | El piloto usa modelos clásicos. La justificación y el alcance se explican arriba. |
| Modelo | Benchmark estadístico y explicación detallada | Sí | Se detalla la regresión logística de alertas, sus entradas, ajustes y cortes. |
| Evaluación | Pruebas válidas, relevantes y respaldadas en la literatura | Sí | Cortes temporales, referencias y comparación bajo el mismo cupo. Se documenta la necesidad de una reserva nueva. |
| Evaluación | Métricas adecuadas para el modelo y el reto | Sí | Precisión, cobertura y anticipación en alertas, MAE en duración y F1 macro con cobertura en tickets. |
| Evaluación | Interpretación correcta de resultados | Sí | Se documentan falsas alertas, alcance, sesgo y diferencias entre validación y reserva. |
| Refinamiento | Refinamiento después de la primera iteración | Sí | Se probaron recurrencia, ponderación reciente y una política selectiva con umbral. Las mejoras en validación se contrastaron en reserva. |
| Refinamiento | Comparación de alternativas además del benchmark | Sí | Se compararon árboles y combinaciones bajo los mismos cortes. Si el módulo exige que estas alternativas sean redes profundas, ese alcance queda sin cubrir. |
