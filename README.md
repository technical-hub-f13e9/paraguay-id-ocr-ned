# Evaluacion OCR: NED y Exact Match Accuracy (EMA)

## Una evaluacion

Desde la raiz del proyecto:

```powershell
python mediciones/ocr_ned_evaluation.py --ground-truth /path/ground_truth.csv --predictions /path/resultados_normalizados.csv --output /path/metricas_ned.xlsx
```

`--results` es alias de `--predictions`. Sin `--output` se guarda junto a las predicciones. Las rutas relativas parten del directorio actual. CSV con `archivo` o `filename` y los siete campos documentales. Se detecta el separador; `--gt-sep` y `--pred-sep` permiten especificarlo. Se conserva el texto y sus ceros iniciales.

La normalizacion existente compacta espacios y aplica `upper()`; conserva tildes. No se alteran las formulas ni las agrupaciones NED: texto (apellidos, nombres, lugar_nacimiento, sexo), fechas (fecha_nacimiento, fecha_vencimiento), identificacion (numero_documento) y general (siete campos).

EMA = correctos / evaluados * 100. Se deriva del NED individual: cero significa correcto; mayor que cero, incorrecto. No hay tolerancia numerica. Ambos vacios cuentan como coincidencia; prediccion vacia con referencia no vacia es incorrecta. NED ausente, no numerico, infinito o fuera de [0,1] produce un error de evaluacion, sin omitir campos. Cada campo pesa igual dentro de su categoria.

La evaluacion individual mantiene la union por archivos coincidentes e informa los registros sin correspondencia. Para comparar conjuntos completos usar el ejecutor experimental, que exige cobertura exacta y rechaza registros faltantes o sobrantes. No genera analisis por tipo de transformacion.

## Tres modelos y seis conjuntos

```powershell
python mediciones/evaluate_experiments.py
```

Opciones: `--experiments /path/experimento` y `--output /path/reportes`. Por defecto lee y guarda en `experimento` en la raiz. Cada medicion se guarda junto a las predicciones: `experimento/{conjunto}/resultado/{modelo}/metricas_ned.xlsx`, con sus CSV y Markdown. Por ejemplo: `experimento/original/resultado/deepseek/metricas_ned.xlsx`. `--output` permite elegir otra raiz conservando esa estructura.

| Carpeta | Conjunto |
| --- | --- |
| original | Real original |
| aumentada | Real augmented |
| sintetico | Synthetic original |
| sintetico_aum | Synthetic augmented |

Por carpeta se usa `gt.csv` y `resultado/{deepseek,paddleocr,mineru}/resultado_dep.csv`. Los modelos son DeepSeek-OCR, PaddleOCR-VL y MinerU2.5. El ground truth sintetico aumentado incluye originales: se selecciona exclusivamente `source_type=synthetic_augmented` para ese subconjunto.

Se calculan ademas Real combined y Synthetic combined concatenando sus detalles originales y aumentados. Se suman los campos correctos y evaluados; no se promedian porcentajes de subconjuntos. Se rechazan identificadores duplicados en el combinado. En los datos actuales: 50 y 350 imagenes reales (400 combinadas); 100 y 700 sinteticas (800 combinadas).

## Reportes

Cada evaluacion produce Excel con `detalle` (NED existente, EMA por campo/categoria y conteos por imagen), `resumen` (promedios NED) y `ema` (siete campos y cuatro categorias, cantidad de imagenes, campos evaluados, correctos, incorrectos y porcentaje EMA). Se exporta cada hoja a CSV junto al Excel y una tabla Markdown de EMA.

Los combinados se guardan en `experimento/real_combinado/resultado/{modelo}` y `experimento/sintetico_combinado/resultado/{modelo}`.

`experimento/comparacion_ema.xlsx` consolida los 18 resultados modelo/conjunto, los detalles de los cuatro conjuntos base y una hoja `cobertura` con los conteos de correspondencias. Los combinados tienen tambien sus propios reportes completos. La precision de calculo y los valores numericos de Excel/CSV se conservan completos. Excel muestra EMA con formato `0.00` y Markdown con dos decimales, en escala 0-100 (no fraccion). Una nueva ejecucion reemplaza los archivos del mismo destino.

## Validacion

Dependencias: `pandas rapidfuzz openpyxl`.

```powershell
python -m unittest discover -s mediciones -p test_ema.py -v
```

Pruebas de extremos 0/100, limites, NED invalido/ausente, igualdad tras normalizacion, campos vacios, coherencia entre campos y categorias, combinacion ponderada, formulas NED y exportaciones. Tambien se compararon los detalles NED de los doce conjuntos base contra el evaluador anterior a incorporar EMA: mismos valores por imagen, campo y categoria.

## Consolidacion de rendimiento computacional

Ejecutar solamente la consolidacion de benchmarks existentes, sin inferencias:

```powershell
python mediciones/consolidate_benchmarks.py
```

Opciones: `--experiments /path/experimento`, `--output /path/comparacion_rendimiento.xlsx`. Por defecto guarda `experimento/comparacion_rendimiento.xlsx` y un CSV por hoja. `evaluate_experiments.py` incorpora las mismas cuatro hojas automaticamente a `comparacion_ema.xlsx`.

- `rendimiento_general`: una fila por modelo, media y suma de tiempos de inferencia en segundos, media de picos y maximo pico GPU en MiB.
- `rendimiento_conjuntos`: esos indicadores para los cuatro conjuntos base y los dos combinados.
- `benchmark_detalle`: mediciones individuales, errores, validez y archivo fuente.
- `benchmark_fuentes`: archivo seleccionado, candidatos, cobertura y estado por conjunto/modelo.

Busca `ocr_benchmark_FECHA_HORA.xlsx` en `experimento/{conjunto}/resultado/{modelo}` y selecciona el mas reciente por la fecha del nombre, sin sumar ejecuciones repetidas. Si no existe uno fechado, acepta `ocr_benchmark.xlsx` o `benchmark.xlsx` directamente en esa carpeta. Dos archivos heredados son ambiguos y requieren resolver la seleccion. No usa el Excel resumen de la raiz ni recorre carpetas de resultados combinados.

Lee `Resultados`, nunca promedia los `Promedios` precomputados. Identifica imagenes mediante `filename` o `archivo` y las contrasta con `gt.csv` (solo variantes aumentadas en sintetico_aum); si falta usa `resultado_dep.csv` o `resultados.csv`. Se prioriza el ground truth para que resultados OCR parciales no inflen la cobertura. Registra el CSV utilizado en `population_source`. Omite imagenes ajenas al conjunto registrando su cantidad. Errores, metricas ausentes, no finitas o negativas se conservan en el detalle pero se excluyen de los agregados y se cuentan explicitamente. Archivos faltantes/invalidos aparecen en cobertura; cero mediciones validas produce valores vacios, no cero. Identificadores duplicados invalidan el archivo. Para comparar modelos con cobertura distinta revisar las poblaciones antes de interpretar los promedios.

El promedio general y los combinados usan filas individuales; no promedian promedios de conjuntos y no duplican las filas combinadas. La memoria corresponde a los campos historicos `gpu_inference_peak_mb`, realmente MiB. Se informa tanto la media de picos por imagen como el maximo registrado. No es porcentaje de utilizacion GPU ni memoria exclusiva del proceso. Los tiempos son los registrados por el servidor y no incluyen el coste HTTP ni las pausas entre consultas. La carga queda disponible en el detalle, pero no se promedia como si fueran cargas independientes.

Las carpetas identifican familias de modelos, no certifican la revision del checkpoint que genero un archivo. Al seleccionar el ultimo benchmark, comprobar que corresponda a la misma ejecucion y version de las predicciones. No se infiere esa correspondencia a partir de la fecha.

Pruebas de consolidacion:

```powershell
python -m unittest discover -s mediciones -p "test_*.py" -v
```
