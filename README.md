# Clasificación Supervisada: Detección de Indicadores de Depresión en Adolescentes

> **Asignatura:** Aprendizaje Automático  
> **Tarea:** S2 — Clasificación técnica mediante aprendizaje supervisado  
> **Dataset:** Teen Mental Health and Lifestyle Dataset  
> **Herramienta:** Google Colab (Python 3)

---

## | DESCRIPCIÓN DEL PROYECTO

Este proyecto implementa un pipeline completo de aprendizaje supervisado para detectar patrones de riesgo de depresión en adolescentes entre 13 y 19 años. Se utilizan variables de comportamiento digital (uso de redes sociales, tiempo de pantalla) y factores de estilo de vida (horas de sueño, rendimiento académico, actividad física) para clasificar la variable objetivo binaria `depression_label`.

Se desarrollaron, entrenaron y compararon cuatro clasificadores supervisados, documentando cada etapa del proceso: análisis exploratorio, preprocesamiento, implementación, evaluación y conclusiones técnicas.

---

## | METODOLOGÍA

El desarrollo del proyecto siguió un pipeline estructurado en cinco etapas secuenciales,
alineadas con las buenas prácticas del aprendizaje automático supervisado:

1. **Análisis Exploratorio de Datos (EDA):** Se inspeccionó la distribución de variables,
   tipos de datos y balance de clases. Se identificó un desbalance severo en la variable
   objetivo (97.42% vs. 2.58%), lo que orientó todas las decisiones posteriores de
   preprocesamiento y selección de métricas. Se generaron visualizaciones de correlación,
   boxplots y distribuciones para identificar patrones relevantes entre las variables
   predictoras y la clase objetivo.

2. **Preprocesamiento:** Se aplicó imputación con mediana para variables numéricas y moda
   para categóricas como medida preventiva. Las variables categóricas (`gender`,
   `platform_usage`, `social_interaction_level`) fueron codificadas mediante
   `LabelEncoder`, instanciando un objeto independiente por columna. El dataset se dividió
   en conjuntos de entrenamiento (80%) y prueba (20%) con `stratify=y` para preservar
   la proporción del desbalance. El escalado con `StandardScaler` se ajustó exclusivamente
   sobre el conjunto de entrenamiento y se aplicó al de prueba, evitando así el
   *data leakage*.

3. **Implementación de clasificadores:** Se entrenaron cuatro modelos supervisados —Árbol
   de Decisión, SVM, Random Forest y Regresión Logística—, todos configurados con
   `class_weight='balanced'` para penalizar proporcionalmente los errores sobre la clase
   minoritaria. El Árbol de Decisión incorporó validación cruzada de 5 folds para
   verificar la estabilidad de sus resultados, y su estructura fue visualizada para
   auditar las reglas de decisión aprendidas.

4. **Evaluación y comparación experimental:** Los modelos fueron evaluados sobre el
   conjunto de prueba utilizando las métricas de Precisión, Recall, F1-score y AUC-ROC,
   priorizando las dos últimas dado el contexto de desbalance. Se generaron matrices de
   confusión individuales para analizar la distribución de falsos positivos y falsos
   negativos, una tabla resumen comparativa y un gráfico de barras con las métricas
   obligatorias por modelo.

5. **Interpretabilidad:** Se complementó el análisis con la visualización del árbol de
   decisión, las variables más importantes del Random Forest y los coeficientes de la
   Regresión Logística, aportando transparencia sobre los factores que cada modelo
   identifica como determinantes en la predicción de indicadores de depresión.

---

## | ESTRUCTURA DEL REPOSITORIO

```
├── Teen_Mental_Health_Dataset.csv               # Dataset original
├── AA_Clasificación_técnica_mediante_           # Notebook principal en Google Colab
│   aprendizaje_supervisado_Tarea_S2.ipynb
└── README.md                                    # Este archivo
```

---

## | DATASET

| Característica | Detalle |
|---|---|
| **Nombre** | Teen Mental Health and Lifestyle Dataset |
| **Fuente** | [Kaggle — algozee/teenager-menthal-healy](https://www.kaggle.com/datasets/algozee/teenager-menthal-healy) |
| **Registros** | 1,200 |
| **Variables** | 13 (12 predictoras + 1 objetivo) |
| **Variable objetivo** | `depression_label` (0 = Sin depresión, 1 = Con depresión) |
| **Desbalance de clases** | 97.42% clase 0 / 2.58% clase 1 |
| **Valores nulos** | Ninguno |

### | VARIABLES DEL DATASET

| Variable | Tipo | Descripción |
|---|---|---|
| `age` | int | Edad del adolescente (13–19 años) |
| `gender` | categórica | Género |
| `daily_social_media_hours` | float | Horas diarias en redes sociales |
| `platform_usage` | categórica | Plataforma principal (TikTok, Instagram, etc.) |
| `sleep_hours` | float | Horas de sueño por noche |
| `screen_time_before_sleep` | float | Tiempo de pantalla antes de dormir (horas) |
| `academic_performance` | float | Rendimiento académico (escala 1–10) |
| `physical_activity` | float | Nivel de actividad física |
| `social_interaction_level` | categórica | Nivel de interacción social |
| `stress_level` | int | Nivel de estrés (escala 1–10) |
| `anxiety_level` | int | Nivel de ansiedad (escala 1–10) |
| `addiction_level` | int | Nivel de adicción a dispositivos (escala 1–10) |
| `depression_label` | int | **Variable objetivo** (0 = No / 1 = Sí) |

---

## | ETAPAS DEL PIPELINE

### 1. Análisis Exploratorio de Datos (EDA)

- Inspección de tipos de datos y distribución de clases
- Identificación del desbalance severo: 97.42% clase 0 vs. 2.58% clase 1
- Matriz de correlación: `depression_label` correlaciona principalmente con `stress_level` (0.17), `anxiety_level` (0.17) y negativamente con `sleep_hours` (-0.19)
- Visualizaciones: distribución de clases, boxplots por género, histograma de uso de redes sociales
- Análisis de outliers en variables críticas: `sleep_hours`, `stress_level`, `anxiety_level`

### 2. Preprocesamiento

| Decisión | Justificación |
|---|---|
| Imputación con mediana (numéricas) y moda (categóricas) | Robustez ante posibles valores atípicos |
| `LabelEncoder` por variable (objeto independiente por columna) | Permite invertir la codificación si se requiere |
| División 80/20 con `stratify=y` | Mantiene la proporción del desbalance en ambos conjuntos |
| `StandardScaler` aplicado solo sobre train | Evita *data leakage* hacia el conjunto de prueba |

### 3. Modelos Implementados

Se entrenaron cuatro clasificadores supervisados. Todos configurados con `class_weight='balanced'` para mitigar el efecto del desbalance de clases:

| # | Modelo | Parámetros clave |
|---|---|---|
| 1 | Árbol de Decisión | `max_depth=4`, `class_weight='balanced'` |
| 2 | SVM | `kernel='rbf'`, `C=1.5`, `gamma='auto'`, `class_weight='balanced'` |
| 3 | Random Forest | `n_estimators=100`, `max_depth=10`, `class_weight='balanced'` |
| 4 | Regresión Logística | `max_iter=1000`, `class_weight='balanced'` |

---

## | RESULTADOS

### Tabla resumen de métricas (clase positiva: depresión)

| Modelo | Precisión | Recall | F1-score | AUC-ROC |
|---|---|---|---|---|
| Árbol de Decisión | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Random Forest | 1.0000 | 0.6667 | 0.8000 | 1.0000 |
| SVM | 0.5714 | 0.6667 | 0.6154 | 0.9872 |
| Regresión Logística | 0.4286 | 1.0000 | 0.6000 | 0.9943 |

### Matrices de confusión (conjunto de prueba, n=240)

| Modelo | VP | FP | FN | VN |
|---|---|---|---|---|
| Árbol de Decisión | 6 | 0 | 0 | 234 |
| Random Forest | 4 | 0 | 2 | 234 |
| SVM | 4 | 3 | 2 | 231 |
| Regresión Logística | 6 | 8 | 0 | 226 |

> VP = Verdaderos Positivos, FP = Falsos Positivos, FN = Falsos Negativos, VN = Verdaderos Negativos

---

## | CONCLUSIONES TÉCNIAS

- **Árbol de Decisión** obtiene F1=1.00 en el conjunto de prueba, pero la validación cruzada (F1 promedio=0.75 ± 0.28) revela inestabilidad. El resultado perfecto se explica porque los casos positivos están casi linealmente separados en `stress_level` y `sleep_hours`, no por generalización robusta del modelo.

- **Random Forest** es el modelo más equilibrado: F1=0.80 y AUC-ROC=1.00, sin falsos positivos. Recomendado cuando se prioriza no generar falsas alarmas.

- **Regresión Logística** logra Recall=1.00 (detecta todos los casos de depresión), a costa de 8 falsos positivos. Recomendada en contextos clínicos donde omitir un caso positivo es más costoso que una falsa alarma.

- **SVM**, con la corrección de `class_weight='balanced'`, supera su falla inicial de clasificar todo como clase 0, alcanzando F1=0.62. Sin este parámetro, el modelo obtiene Recall=0.00 e ignora completamente la clase minoritaria.

- El desbalance severo (2.58%) es el factor dominante en este problema. El uso de `class_weight='balanced'` en todos los modelos y la priorización de F1-score y Recall sobre Accuracy son las decisiones más críticas del pipeline.

---

## | REQUISITOS Y EJECUCIÓN

Este notebook fue desarrollado en **Google Colab**. No requiere instalación adicional ya que todas las librerías utilizadas están disponibles en el entorno por defecto.

### Librerías utilizadas

```python
pandas
numpy
matplotlib
seaborn
scikit-learn
warnings
```

### Pasos para ejecutar

1. Abrir el archivo `.ipynb` en [Google Colab](https://colab.research.google.com/)
2. Subir el archivo `Teen_Mental_Health_Dataset.csv` al entorno de Colab (carpeta raíz `/content/`)
3. Ejecutar las celdas en orden secuencial desde la sección 1 hasta la sección 5

---

## | REFERENCIAS

- Dataset: [Kaggle — Teenager Mental Health Dataset](https://www.kaggle.com/datasets/algozee/teenager-menthal-healy)
- Scikit-learn Documentation: [https://scikit-learn.org](https://scikit-learn.org)
- Documentación de pandas: [https://pandas.pydata.org](https://pandas.pydata.org)
