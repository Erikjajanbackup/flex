# FLEXCHALLENGE

Piloto de mantenimiento para Flex. El equipo evaluó tres tareas con registros históricos: priorizar alertas de paro para las próximas 24 horas, estimar la duración de un paro al iniciarse y sugerir una categoría al cerrar un ticket.

- [Reporte para Flex y revisión de los 15 indicadores](docs/reporte-flex.md)
- [Correcciones por módulo](#correcciones)
- [Instalación y estructura](#instalación-y-estructura)
- [Reproducción del reporte de validación](#entrega-de-validación-reproducible)
- [Análisis exploratorio](EDA_mantenimiento.ipynb)

## Correcciones

La tabla reúne cambios verificables en el proyecto. La atribución a cada profesor está pendiente de cotejar con las devoluciones originales de las actividades intermedias.

| Módulo | Cambio verificable | Evidencia | Comentario del profesor |
| --- | --- | --- | --- |
| Reto | Se distinguieron los tres momentos de predicción y se documentaron los límites del piloto, las métricas y las preguntas que Flex debe validar. | [Reporte para Flex](docs/reporte-flex.md#alcance-y-requerimientos) | Pendiente de cotejo |
| 1. Big Data | Se documentó el tamaño de los extractos, el procesamiento por lotes y por qué el piloto cabe en una sola máquina. | [Almacenamiento y manejo](docs/reporte-flex.md#datos-almacenamiento-y-big-data) | Pendiente de cotejo |
| 2. Técnicas y arquitecturas de deep learning | Se añadieron variables de recurrencia y se compararon variantes de regresión logística, árboles y su combinación. Se documentó la decisión de no entrenar una red neuronal en este piloto. | [Alertas](#alertas-de-paro-con-24-horas-de-antelación) y [decisión sobre deep learning](docs/reporte-flex.md#decisión-sobre-deep-learning) | Pendiente de cotejo |
| 4. Cómputo en la nube | Se describieron las claves de las fuentes, las salidas por corrida y un diseño por lotes para una eventual operación en infraestructura del socio. | [Diseño de datos](docs/reporte-flex.md#datos-almacenamiento-y-big-data) | Pendiente de cotejo |
| 5. Estadística avanzada para la ciencia de datos | Se detalló el benchmark de regresión logística y se documentó la separación entre validación temporal y reserva. | [Benchmark y evaluación](docs/reporte-flex.md#benchmark-de-regresión-logística) | Pendiente de cotejo |

Para cerrar el registro de cada actividad, anotar el profesor, fecha, comentario original o enlace a la devolución, cambio aplicado y evidencia. Si hubo varios comentarios en el mismo módulo, registrar cada uno por separado.

## Instalación y estructura

Desde la raíz del proyecto, con Python 3.12 y PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-clasificacion.txt "pandas>=2.2,<4" "reportlab>=4,<5"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Esta instalación cubre los scripts de las tres tareas, las pruebas y el PDF de validación. `requirements.txt` incluye también las dependencias del notebook exploratorio.

| Ruta | Contenido |
| --- | --- |
| [`docs/`](docs/reporte-flex.md) | Reporte para Flex y evidencia de la rúbrica. |
| `data/` | Los dos libros fuente. |
| [`predecir_paros.py`](predecir_paros.py) y [`mantenimiento_predictivo.py`](mantenimiento_predictivo.py) | Alertas de 24 horas y estimación de duración, respectivamente. |
| [`clasificador_tickets.py`](clasificador_tickets.py) y [`optimizar_clasificador.py`](optimizar_clasificador.py) | Clasificación de tickets y comparación de configuraciones. |
| [`pipeline_validacion.py`](pipeline_validacion.py) y [`generar_reporte_validacion.py`](generar_reporte_validacion.py) | Exportación y validación de tickets, y generación del PDF comparativo. |
| `tests/` | Pruebas automatizadas de las tres tareas. |

## Alertas de paro con 24 horas de antelación

`predecir_paros.py` prioriza hasta cinco etiquetas `Equipo` cada día a las 07:00, hora local. Estima si habrá al menos un paro registrado en las próximas 24 horas. El objetivo incluye mantenimiento correctivo y fallas de mantenimiento durante un cambio de modelo. Se excluyen los grupos con un paro abierto a la hora de emitir la alerta. El piloto incluye las 73 etiquetas con al menos cinco aperturas durante los primeros 90 días del histórico.

Las variables se calculan con los datos disponibles a la hora de emisión. Además de las frecuencias, la duración de paros cerrados y la actividad reciente de planta, se probaron conteos de días distintos con paro, tasas por día de la semana y por tipo de día (entre semana o fin de semana). Una variante logística dio más peso a los ejemplos recientes. Con un cupo de cinco alertas diarias, el promedio de la logística ampliada, la logística reciente y los árboles de recurrencia obtuvo la mayor precisión media en las dos ventanas de validación. Cada ventana objetivo abarca desde después de la hora de emisión hasta las 07:00 del día siguiente inclusive.

| Estrategia | Precisión media en validación | Precisión en reserva | Aciertos de 565 | Paros cubiertos de 1,409 elegibles |
| --- | ---: | ---: | ---: | ---: |
| Frecuencia histórica | 15.1% | 26.5% | 150 | 364 |
| Frecuencia de los últimos 7 días | 21.7% | 25.5% | 144 | 357 |
| Regresión logística | 22.1% | 28.5% | 161 | 400 |
| Árboles | 24.2% | 28.0% | 158 | 409 |
| Regresión logística ampliada | 24.5% | 28.5% | 161 | 397 |
| Árboles ampliados | 20.7% | 25.8% | 146 | 357 |
| Regresión logística con recurrencia | 24.0% | 28.0% | 158 | 415 |
| Regresión logística con mayor peso reciente | 24.3% | 27.1% | 153 | 380 |
| Árboles con recurrencia | 24.1% | 28.0% | 158 | 397 |
| Promedio de tres modelos | 25.2% | 28.3% | 160 | 396 |

La reserva incluye 113 emisiones diarias del 1 de mayo al 21 de agosto de 2026. Se reutilizó la reserva del primer piloto, por lo que la comparación de mejoras sigue siendo exploratoria. Una alerta acertada puede cubrir varios paros del mismo grupo en un día.

El modo `--alta-confianza` usa un umbral de puntaje de **0.28** con los árboles de recurrencia. El umbral se eligió para conservar la mayor cantidad de alertas entre las estrategias que alcanzaron al menos **35%** de precisión y emitieron al menos 20 alertas en cada ventana de validación. En la reserva obtuvo **37.0%** (70 aciertos y 119 falsas alertas), con una mediana de **8.3 horas** de antelación al primer paro acertado. Cubrió **211 de 1,409 paros elegibles (15.0%)**. La versión anterior obtuvo **37.2%** y cubrió **131 (9.3%)** con 113 alertas. El modo selectivo puede emitir cero alertas en un día.

`Equipo` es la etiqueta de agrupación del libro y puede abarcar distintos tipos de máquina. La simulación toma `Opened` y `Update` como inicio y fin, supone que esos estados estaban disponibles a la hora correspondiente y cuenta una sola apertura por etiqueta e instante. Un día sin registro puede incluir tiempo sin operación. Para validar alertas por máquina en campo se requieren identificadores de activo, horarios de operación y datos actualizados. El archivo del piloto termina el 23 de agosto de 2026.

```powershell
.\.venv\Scripts\python.exe predecir_paros.py evaluar
.\.venv\Scripts\python.exe predecir_paros.py predecir --fecha 2026-08-21
.\.venv\Scripts\python.exe predecir_paros.py predecir --fecha 2026-08-18 --alta-confianza
```

Se puede pasar `--archivo` con el libro o un CSV UTF-8 con `Equipo`, `Opened`, `Update` y `Reason`. La evaluación escribe `informe.json`, `alertas_reserva.csv` y `modelo.joblib` en `salidas/alertas_paros/`. El segundo comando muestra un ejemplo histórico con el modelo ajustado antes de la reserva y la última apertura disponible al emitir el pronóstico.

## Entrega de validación reproducible

El reporte de cinco páginas se genera en `output/pdf/reporte_validacion_mantenimiento.pdf` y reúne la clasificación de tickets al cierre y la estimación de duración de paros al inicio. Los libros de `data/` son las fuentes disponibles en el repositorio. Los comandos `exportar` proyectan sus columnas originales a CSV sin modificar los libros. Si ya tienes los CSV con esos encabezados, pasa sus rutas directamente a `validar` y `entrenar`.

```powershell
# Tickets, hoja Data. CSV con Number, Work Description (Close Details), Dispositivo.
.\.venv\Scripts\python.exe pipeline_validacion.py exportar salidas/validacion_tickets/tickets_original.csv
.\.venv\Scripts\python.exe pipeline_validacion.py validar salidas/validacion_tickets/tickets_original.csv

# Paros, hoja 2024. CSV con Equipo, Opened, Update, Ticket, Downtime.
.\.venv\Scripts\python.exe mantenimiento_predictivo.py exportar salidas/validacion_paros/paros_original.csv
.\.venv\Scripts\python.exe mantenimiento_predictivo.py entrenar --archivo salidas/validacion_paros/paros_original.csv --salida salidas/validacion_paros --modelo salidas/validacion_paros/duracion_paro.joblib

.\.venv\Scripts\python.exe generar_reporte_validacion.py
```

Los CSV de entrada usan coma y UTF-8, con o sin BOM. Las fechas de paros se exportan en formato ISO y se interpretan en hora local.

- **Tickets:** `salidas/validacion_tickets/` contiene `entrenamiento.csv`, `validacion.csv`, `desbalance.csv`, `matriz_confusion.csv`, `metricas_por_clase.csv` y `resultados.json`. Solo `texto` se usa como predictor y `categoria` es la etiqueta. El archivo de validación conserva las clases excluidas y las marca con `en_catalogo=0`. Las métricas y la matriz de 34 clases se calculan dentro del catálogo. Los umbrales por clase son exploratorios y se obtienen al barrer la validación agrupada. La corrida del reporte fija TF-IDF + SVM lineal sin ponderación ni submuestreo y usa como referencia la clase mayoritaria.
- **Paros:** `salidas/validacion_paros/particiones/` contiene entrenamiento y evaluación por fecha de corte. `2025-11-01` y `2026-02-01` son los cortes de validación. `2026-05-01` contiene el entrenamiento final y la reserva temporal. `paro_h` es la etiqueta. `fin`, `ticket` y `fila_excel` son campos de auditoría. `informe.json` reúne métricas por ventana y en reserva.

## Estimación de duración de paros

`mantenimiento_predictivo.py` estima cuántas horas durará un intervalo de paro al inicio. Lee la hoja `2024` de `data/Resumen Downtime Current.xlsx`. La etiqueta es `Downtime` en horas, contrastada con la diferencia entre inicio y fin con tolerancia de un segundo. Se descartaron dos duraciones inválidas o discrepantes y las 12 filas correspondientes a seis intervalos repetidos. Quedaron 10,153 intervalos, 1,773 de ellos sin un identificador de ticket válido para verificar cruces.

Se compararon una mediana global, una mediana por etiqueta `Equipo` y un modelo de árboles con `Equipo`, hora y día de la semana. `Equipo` aparece asociado a distintos tipos de máquina y se usa como etiqueta del registro. El fin se usa para comprobar la duración y la disponibilidad de la etiqueta en cada corte. El ticket se usa para excluir los grupos que cruzan un corte. Motivo, marca y tipo se dejaron fuera hasta confirmar cuándo están disponibles.

La selección se hizo por error absoluto medio (MAE) en dos ventanas de tres meses, de noviembre de 2025 a abril de 2026. La reserva abarca 1,923 intervalos iniciados desde el 1 de mayo hasta el 23 de agosto de 2026.

| Método | MAE medio en validación (min) | MAE en reserva (min) |
| --- | ---: | ---: |
| Mediana global | 44.6 | 48.1 |
| Mediana por `Equipo` | **44.2** | **47.8** |
| Árboles con hora y día | 44.5 | 47.8 |

La mediana por `Equipo` usa la mediana global si hay menos de 20 intervalos históricos con esa etiqueta. La mejora en reserva frente a la mediana global fue de 0.3 minutos. El percentil 90 del error absoluto fue de 90.2 minutos y la estimación quedó 27.4 minutos por debajo de la duración real en promedio. El experimento mide duración desde el inicio del paro. Anticipar fallas antes de que ocurra un paro requiere otra variable objetivo y un historial que permita observar también los periodos sin falla.

```powershell
.\.venv\Scripts\python.exe mantenimiento_predictivo.py entrenar
.\.venv\Scripts\python.exe mantenimiento_predictivo.py predecir --equipo 'La Mole' --inicio '2026-11-09 09:00'
```

Los resultados detallados están en `salidas/mantenimiento_predictivo/informe.json` y `salidas/mantenimiento_predictivo/predicciones_reserva.csv`. El estimador ajustado con datos previos al corte se guarda en `modelos/duracion_paro.joblib`.

## Clasificación de tickets

Clasificación del trabajo descrito en **Q** según **AB (Dispositivo)** del archivo `data/Clasificacion de Tickets 2021.xlsm`, hoja `Data`. La entrada del modelo es exclusivamente Q. El libro original y el análisis exploratorio existente no se modifican.

## Resultado actual

Se ejecutaron **34 configuraciones × 3 folds por grupos**, con cuatro equivalencias provisionales. Ganó por F1 macro medio la combinación de palabras y caracteres, `C=1`, `class_weight="balanced"`, sin undersampling.

**No se obtuvo una mejora consistente.** El pequeño aumento de F1 macro en validación no se sostuvo en la reserva:

| Medición, con el mismo catálogo y partición | Referencia anterior reentrenada | Seleccionada por CV |
| --- | ---: | ---: |
| F1 macro medio de validación | 0.5526 | 0.5542 |
| Exactitud media de validación | 59.00% | 59.43% |
| F1 macro en reserva | 0.5526 | 0.5476 |
| Exactitud en reserva | 60.06% | 57.12% |
| Top-3 en reserva | 83.44% | 81.58% |

El modelo seleccionado se guarda por el criterio definido antes de abrir la reserva; no se vuelve a elegir a partir de su resultado. La referencia de esta tabla reproduce la configuración antigua sobre los mismos datos actuales, no el modelo histórico de 48 categorías. La desviación del F1 macro entre folds del seleccionado es 0.0109; la diferencia media es pequeña y no demuestra una mejora estable.

El catálogo actual tiene **34 categorías** con al menos 20 textos limpios únicos en desarrollo y al menos tres grupos independientes. Cubre **646 de 950 textos limpios reservados (68%)**, correspondientes a 34 de las 188 categorías presentes en la reserva. Contando las categorías excluidas como errores, la exactitud sobre toda la reserva es **38.84%**. El mínimo ahora se calcula solo con desarrollo para no decidir el catálogo a partir de la prueba. No comparar directamente con las cifras históricas de 360 o 48 categorías.

La reserva no participó en la selección de esta corrida. Sin embargo, todos estos datos ya habían participado en versiones anteriores: **no constituye una nueva validación externa**. Para confirmar mejoras hacen falta tickets nuevos. El modelo guardado se ajustó con 2,593 textos de desarrollo; la reserva no se incorporó al reajuste final.

La optimización genera el informe completo en `salidas/optimizacion/resumen.md`.

## Uso

Desde la raíz del proyecto, en PowerShell:

```powershell
# Repetir búsqueda, selección y evaluación por grupos
.\.venv\Scripts\python.exe clasificador_tickets.py optimizar

# Clasificar un texto con el modelo seleccionado
.\.venv\Scripts\python.exe clasificador_tickets.py predecir "se relleno tanque de aceite"

# Clasificar Q y exportar CSV sin modificar AB
.\.venv\Scripts\python.exe clasificador_tickets.py archivo
```

El modelo activo está en `modelos/clasificador_tickets.joblib`. El modelo anterior se conservó en `modelos/clasificador_tickets_antes_optimizacion.joblib` y se puede usar mediante `--modelo`. Los modelos y las salidas son archivos generados excluidos de Git; deben generarse en otra copia del proyecto. Cargar únicamente modelos propios o de confianza.

Desde Python o un notebook en la raíz:

```python
from clasificador_tickets import cargar_modelo, clasificar_texto, predecir_textos

modelo = cargar_modelo()
print(clasificar_texto("se relleno tanque de aceite", modelo))
resultados = predecir_textos(["se ajusta sensor eje c", "se cambia resistencia zona 1", ""], modelo)
```

Los puntajes SVM ordenan las alternativas; no son probabilidades calibradas. Los textos vacíos o sin vocabulario conocido devuelven `None`. Un texto de una categoría excluida puede recibir una sugerencia incorrecta del catálogo; no se implementó detección de categorías desconocidas.

Opciones de `optimizar`: `--archivo`, `--hoja`, `--modelo`, `--salida`, `--equivalencias`, `--minimo-registros 20`, `--folds 3` (o 5), `--candidatos-aleatorios 24` y `--semilla 20261013`. La búsqueda incluye diez comparaciones fijadas de antemano y 24 configuraciones adicionales aleatorias sin duplicados. Repetirla sobre la misma reserva no produce otra validación independiente.

El comando anterior `entrenar` sigue disponible como ruta sencilla con el filtro de 20 y undersampling de Operation, sin optimización por folds ni equivalencias. También reemplaza el modelo indicado. Para el procedimiento actual, utilizar `optimizar`.

## Preparación y evaluación

1. Se forman grupos transitivos por ticket o texto normalizado **antes** de eliminar duplicados o contradicciones. Se reserva 20% de los grupos antes de seleccionar categorías o modelos.
2. Se aplican las cuatro equivalencias de `equivalencias_dispositivos.json` a las etiquetas antes de detectar contradicciones, deduplicar y contar. Son hipótesis autorizadas para experimentar, **no validadas por mantenimiento**. No se fusionan ejes, zonas ni actividades con componentes.
3. Se eliminan textos con etiquetas contradictorias y se cuenta una sola vez cada texto/categoría. Para elegir el catálogo solo se cuenta desarrollo: mínimo de 20 textos y tantos grupos independientes como folds.
4. `StratifiedGroupKFold` genera folds de desarrollo sin grupos, tickets ni textos compartidos. La estratificación intenta conservar proporciones; el archivo de auditoría informa categorías ausentes y tamaños por fold.
5. TF-IDF se aprende únicamente con entrenamiento de cada fold, después de cualquier muestreo. Se conserva `no`, números, letras individuales y abreviaturas. La puntuación separa tokens; un identificador con guiones o puntos puede dividirse.
6. Se comparan palabras, caracteres y ambas; `C` en 0.01/0.1/1/10; pesos None/balanced; `min_df` de palabras en 1/2/3; palabras (1,1)/(1,2); caracteres (3,5)/(2,5). Es una búsqueda pequeña, no exhaustiva.
7. Se comparan también el undersampling anterior de Operation y un límite moderado de 1.5 veces la categoría más frecuente entre las demás. Solo se reduce Operation y solo dentro de entrenamiento; validación y reserva no se balancean.
8. Se elige el mayor F1 macro medio; los desempates usan exactitud media y orden del candidato. La selección se guarda antes de abrir la reserva. Después se evalúan únicamente el seleccionado y la referencia predefinida, sin reelegir.

En esta partición, las cuatro fusiones no incorporaron nuevas categorías que superaran el corte: hubo 34 elegibles tanto antes como después. Sí reunieron variantes dentro de Alignment, Calibration parameters, Process parameters y Power wires. Los conteos están en `equivalencias_aplicadas.csv`.

Documentación consultada: [TfidfVectorizer](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html), [LinearSVC](https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html) y [StratifiedGroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html).

## Errores y definición de AB

AB combina componentes (Motor), actividades (Validation, Installation), ajustes (Alignment) y condiciones (Low oil level). El campo no define por sí solo cuál debe ser la etiqueta principal de un trabajo con varios componentes o acciones.

Se revisaron textualmente 24 errores fuera de fold. Las conclusiones son hipótesis, no correcciones de etiquetas confirmadas por mantenimiento. La revisión está en `revision_errores_validacion.json` y en las columnas de causa y acción de `salidas/optimizacion/muestra_errores_revision.csv`.

- Fila 8444: “se ajusta sensor” no identifica el eje ni el sensor. Conservar letras en TF-IDF no permite recuperar un dato que falta en Q.
- Fila 11141: instalar un imán en una puerta mezcla actividad Installation con componente Security door.
- Fila 10879: motor, sello mecánico y pastilla aparecen en el mismo trabajo; hace falta un criterio de prioridad.
- Fila 9465: la etiqueta Screw cleaning no está sustentada explícitamente en el texto; debe revisarse, no corregirse automáticamente.
- Fila 3437: se mencionan alineación e inyección; el modelo confunde encoder de inyección con expulsión.

No se añadieron campos de contexto por indicación del usuario. Los siguientes avances dependen principalmente de reglas de etiquetado claras y descripciones Q más específicas. No se usó esta revisión para volver a ajustar el modelo después de evaluar la reserva.

## Archivos

- `clasificador_tickets.py`: lectura, limpieza, modelo configurable, predicción y CLI.
- `optimizar_clasificador.py`: partición, búsqueda, selección, evaluación y reportes.
- `equivalencias_dispositivos.json`: diccionario provisional editable.
- `salidas/optimizacion/resumen.md` e `informe.json`: resultados actuales y cobertura.
- `resultados_cv.csv` y `resultados_cv.json`, dentro de esa carpeta: todos los candidatos.
- `particion.json`, `plan_busqueda.json` y `seleccion_antes_prueba.json`: trazabilidad y separación de datos.
- `catalogo_desarrollo.csv`, `equivalencias_aplicadas.csv` y `categorias_modelo.csv`: frecuencias, grupos y cobertura.
- `errores_validacion.csv`, `muestra_errores_revision.csv`, `confusiones_validacion.csv` y `recall_por_categoria.csv`: revisión fuera de fold.
- `evaluacion_reserva.csv` y `reserva_fuera_catalogo.csv`: evaluación y exclusiones de prueba.
- `salidas/predicciones.csv`: predicciones de todas las filas del libro con el modelo activo. No es un conjunto de evaluación. `categoria_ab_en_catalogo` aplica las equivalencias guardadas y señala si AB pertenece al catálogo.

Los archivos anteriores directamente en `salidas/` (como `metricas.json`, `balanceo.csv` y `evaluacion.csv`) corresponden al experimento previo y se conservan como historial. Las métricas actuales están en `salidas/optimizacion/`. Repetir una corrida reemplaza sus reportes generados; la revisión textual de esta corrida se conserva en el JSON de la raíz.
