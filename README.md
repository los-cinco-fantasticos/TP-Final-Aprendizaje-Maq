# TP Final — Aprendizaje de Máquina (CEIA 28Co2026)

## Predicción de Recaudación de Películas en Taquilla (*TMDB Movies Dataset*)

**Integrantes:** Daniel Alejandro Acero Varela, Nicolás Bolé, Tomás Moretti, Leticia Lorena Rodríguez, Juan Ignacio Trentalance

---

## 1. Propuesta de investigación

En la industria cinematográfica, las decisiones de inversión, producción y distribución se toman **antes del estreno** bajo una incertidumbre financiera muy elevada. Este trabajo investiga hasta qué punto es posible **predecir la recaudación en taquilla (`revenue`, en USD)** utilizando exclusivamente información disponible ***ex-ante*** —sin métricas post-estreno como votos o popularidad que introducen fuga de información temporal— y evalúa qué familia de algoritmos de aprendizaje supervisado logra el mejor desempeño frente a baselines estadísticos y de dominio.

### Fuente de los datos
- **Dataset:** asaniczka (2023–2026). *Full TMDB Movies Dataset 2024 (1M+ Movies)* [Versión `1119`]. Kaggle.  
  URL: https://www.kaggle.com/datasets/asaniczka/tmdb-movies-dataset-2023-930k-movies
- **Fuente original:** The Movie Database (TMDB) — https://www.themoviedb.org/

---

## 2. Estructura del repositorio

```text
TP-Final-Aprendizaje-Maq/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── train.csv                                    # Conjunto de entrenamiento limpio (13,808 filas)
│   └── test.csv                                     # Conjunto de prueba limpio (3,453 filas)
└── notebooks/
    ├── 01_analisis_datos_preprocesamiento.ipynb     # Trabajo previo de Análisis de Datos (EDA y preprocesamiento; sin modificar)
    ├── 02_borrador_exploracion_target.ipynb         # Borrador inicial de definición del problema y exploración de targets
    └── 03_tp_final_aprendizaje_maquina.ipynb        # Notebook entregable principal (modelado, validación, evaluación y conclusiones)
```

> **Nota sobre `data/raw/`:** El archivo crudo de Kaggle (~646 MB descomprimido) se descarga automáticamente en `data/raw/` al ejecutar el notebook principal con `DESCARGAR_RAW = True` y está excluido de git mediante `.gitignore`. Si se ejecuta sin conexión (`DESCARGAR_RAW = False`), el notebook carga directamente `data/train.csv` y `data/test.csv`.

---

## 3. Resumen de metodología y resultados principales

- **Universo filtrado:** `17,261` películas únicas con `status == "Released"` y `10,000 <= revenue <= 3,000,000,000` USD (eliminando placeholders como `$1`–`$1,000` y registros corruptos como `$5,000M`, además de depurar `release_year` fuera de `1895–2026` y `budget` fuera de `$1,000–$500M`).
- **Target:** $y = \log(1 + \text{revenue})$ (regresión).
- **Split y validación sin fuga:** 80/20 (`13,808` train / `3,453` test), validación cruzada `KFold(n_splits=5, shuffle=True, random_state=42)` con `FrequencyEncoder`, `TargetEncoder` y `StandardScaler` encapsulados dentro de un `Pipeline` de `scikit-learn`.
- **Métrica principal:** `MAE (log)`, directamente interpretable como **factor de error típico** ($e^{\text{MAE}}$), complementada con `RMSE (log)`, $R^2$ y evaluación operativa en 4 bandas de taquilla (`< 1M`, `1M–10M`, `10M–100M`, `> 100M` USD).

### Desempeño en el conjunto de test (`n = 3,453`)

| Modelo | MAE (log) | RMSE (log) | $R^2$ | Factor de error típico ($e^{\text{MAE}}$) |
|---|---:|---:|---:|---:|
| **XGBoost (Optuna TPE — elegido)** | **1.290** | **1.746** | **0.611** | **3.63×** |
| SVR (RBF — GridSearchCV) | 1.302 | 1.783 | 0.595 | 3.68× |
| Random Forest (RandomizedSearchCV) | 1.306 | 1.768 | 0.601 | 3.69× |
| Heurística (`1.91 × presupuesto`) | 1.495 | 2.034 | 0.472 | 4.46× |
| Baseline constante (mediana) | 2.298 | 2.813 | -0.009 | 9.95× |

- **Clasificación post-hoc en 4 bandas de taquilla (XGBoost):** **60.6%** de acierto exacto y **96.7%** de acierto dentro de `±1` categoría.
- **Brecha por disponibilidad de presupuesto:** `MAE = 1.151` (`~3.16×`) en películas con presupuesto informado (`2,257` casos) vs. `MAE = 1.551` (`~4.72×`) sin presupuesto informado (`1,196` casos).

---

## 4. Cómo reproducir el proyecto

### 1. Crear entorno e instalar dependencias
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Ejecutar el notebook principal
```bash
jupyter notebook notebooks/03_tp_final_aprendizaje_maquina.ipynb
```
O bien ejecutarlo completo por línea de comandos:
```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 notebooks/03_tp_final_aprendizaje_maquina.ipynb
```

- Con `DESCARGAR_RAW = True` (valor por defecto), descarga la versión fijada (`1119`) desde Kaggle, regenera `data/train.csv` y `data/test.csv`, y ejecuta todo el entrenamiento y evaluación.
- Con `DESCARGAR_RAW = False`, corre de forma totalmente offline usando `data/train.csv` y `data/test.csv`.
