# Practica_2_MAAAI

## 1. PREPARACIÓN DE LOS DATOS

### 1.1 CARGA Y UNIFICACIÓN DE DATOS
Los datos están distribuidos en diez ficheros (batch1.dat a batch10.dat). Se carga cada fichero y se unen sus observaciones en un único DataFrame.

En cada fila tenemos: 'batch'(identificador del periodo donde se obtuvo la observación), 'concentración'(concentración del gas en ppmw), 'gas'(clase que se quiere predecir) y por último de 'sensor1' a 'sensor128': las 128 características utilizadas como variables.

El conjunto tiene 13910 observaciones, 128 características, 6 clases y 10 batches. La variable objetivo es 'gas'.

### 1.2 ANÁLISIS DE VALORES AUSENTES

En los ficheros proporcionados no se obtiene ningún valor ausente, por ello no realizamos amputación, no descartamos características por ausencia de datos y no se puede concluir si el mecanismo sería MCAR, MAR O MNAR (como no observamos ausencias, no necesitamos un patrón que permita distinguirlas.)

### 1.4 PARTICIÓN HOLDOUT TEMPORAL

Reservamos el batch más reciente (batch 10) como test final (3600 observaciones, +-26% del conjunto entero) y se utilizan los batches 1 a 9 para llevar acabo los entrenamientos y la validación (10310 observaciones).

El porcentaje de test supera el 10 % aproximado solicitado en el enunciado. Pero así mantenemos el batch completo y no repartimos observaciones de un mismo batch entre entrenamiento y test. 

### 1.5 VALIDACIÓN CRUZADA

Con los batches del 1 al 9 creamos cinco particiones de ventana creciente

|Fold|Batches de entrenamiento|Batch de validación|
|-|-|-|
|1|1–4|5|
|2|1–5|6|
|3|1–6|7|
|4|1–7|8|
|5|1–8|9|

Los primeros cuatro batches forman la ventana inicial de entrenamiento y los cinco siguientes se van usando uno por uno para validar.

### 1.6 NORMALIZACIÓN MIN-MAX

Para cada característica calculamos en entrenamiento su máximo y su mínimo y aplicamos:
\[
x' = \\frac{x-x\_{\\min}}{x\_{\\max}-x\_{\\min}}
]

Para evitar el data leakage, el pipeline debe ajustarse dentro de cada fold: aprende los mínimos y máximos solo con el entrenamiento de ese fold y después transforma su validación. En la evaluación final, se ajusta con los batches 1–9 y luego se aplica al batch 10.


## 2. MODELOS BÁSICOS Y SELECCIÓN DE ATRIBUTOS

### 2.1 FILTRADO DE CARACTERÍSTICAS

Comparamos distintas formas de seleccionar las características de los 128 sensores antes de entrenar los clasificadores:

- ANOVA: calcula un estadístico F para medir cuánto varía cada característica entre las clases de gas (64 características conservadas).

- PEARSON: calcula la correlación lineal de cada característica con indicadores de cada clase; utiliza la mayor correlación absoluta (64 características conservadas).

- SPEARMAN: calcula la correlación por rangos de cada característica con indicadores de cada clase; utiliza la mayor correlación absoluta (64 características conservadas).

- KENDALL TAU: mide la concordancia por rangos entre cada característica y los indicadores de las clases; utiliza la mayor correlación absoluta (64 características conservadas).

- MUTUAL INFORMATION: discretiza cada característica en 10 intervalos basados en cuantiles y calcula su información mutua con la clase  (64 características conservadas).

- RFE:  entrena Logistic Regression y elimina iterativamente el 50 % de las características menos importantes según sus coeficientes (32 características conservadas).

Reducimos las características para quedarnos con las variables que aportan más información, así eliminamos información poco útil, reducimos el ruido, reducimos el tiempo de entrenamiento y reducimos el riesgo de sobreajuste.