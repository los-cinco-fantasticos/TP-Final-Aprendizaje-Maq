# TP Final — Aprendizaje de Máquina (CEIA 28Co2026)

## Predicción de Recaudación de Películas en Taquilla (*TMDB Movies Dataset*)

**Integrantes:** Daniel Alejandro Acero Varela, Nicolás Bolé, Tomás Moretti, Leticia Lorena Rodríguez, Juan Ignacio Trentalance

---

## 1. Propuesta de investigación

En la industria cinematográfica, las decisiones de inversión, producción y distribución se toman **antes del estreno** bajo una incertidumbre financiera muy elevada. Este trabajo investiga hasta qué punto es posible **predecir la recaudación en taquilla (`revenue`, en USD)** utilizando exclusivamente información disponible ***ex-ante*** —sin métricas post-estreno como votos o popularidad que introducen fuga de información temporal— y evalúa qué familia de algoritmos de aprendizaje supervisado logra el mejor desempeño frente a baselines estadísticos y de dominio.

Presentamos dos notebooks que se ejecutan en orden secuencial: la primera ejecuta el EDA, limpieza y preparación y está basado en el trabajo final de la materia Análisis de Datos 28Co2026 de Leticia Lorena Rodríguez y Juan Ignacio Trentalance; la segunda importa los datos de entrenamiento y prueba de la primera, y ejecuta el entrenamiento y validación de los modelos considerados.

### Fuente de los datos
- **Dataset:** asaniczka (2023–2026). *Full TMDB Movies Dataset 2024 (1M+ Movies)*. Kaggle.  
  URL: https://www.kaggle.com/datasets/asaniczka/tmdb-movies-dataset-2023-930k-movies
- **Fuente original:** The Movie Database (TMDB) — https://www.themoviedb.org/

---

## 2. Estructura del repositorio y flujo de trabajo

```text
TP-Final-Aprendizaje-Maq/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── train.csv                                    # Exportado por la notebook 01 (13,767 filas × 29 cols, 0 nulos)
│   └── test.csv                                     # Exportado por la notebook 01 (3,494 filas × 29 cols, 0 nulos)
└── notebooks/
    ├── 01_analisis_datos_preprocesamiento.ipynb     # EDA, limpieza, feature engineering, descarte de vote_count_log y exportación a data/
    └── 02_tp_final_aprendizaje_maquina.ipynb        # Consumo directo de data/train.csv y data/test.csv, modelado, validación y conclusiones
```

### Flujo de datos
1. **`notebooks/01_analisis_datos_preprocesamiento.ipynb`** realiza el EDA, deduplicación, tratamiento de nulos/outliers (`runtime_clipped`), split 80/20, ingeniería de atributos y, en su sección final, descarta `vote_count_log` (fuga temporal), aplica el filtro de películas `Released` con recaudación en `[10,000; 3,000,000,000]` USD, agrega `budget_informado` y las entidades principales limpias (`estudio_principal`, `pais_principal`, `idioma_principal`), y exporta **`data/train.csv`** y **`data/test.csv`**.
2. **`notebooks/02_tp_final_aprendizaje_maquina.ipynb`** carga **exclusivamente** `data/train.csv` y `data/test.csv` generados por la notebook 01 (sin descargar datos de Kaggle), aplica `FrequencyEncoder`, `TargetEncoder` y `StandardScaler` dentro de un `Pipeline` sin fuga en validación cruzada (`KFold(5)`), optimiza hiperparámetros y realiza la evaluación final sobre los datos de prueba.

---

## 3. Resultados principales en test (`n = 3,494`)

- **Target:** $y = \log(1 + \text{revenue})$ (regresión).
- **Métrica principal:** `MAE (log)`, interpretable como **factor de error típico** ($e^{\text{MAE}}$), complementada con `RMSE (log)`, $R^2$ y evaluación operativa en 4 bandas de taquilla (`< 1M`, `1M–10M`, `10M–100M`, `> 100M` USD).

| Modelo | MAE (log) | RMSE (log) | $R^2$ | Factor de error típico ($e^{\text{MAE}}$) |
|---|---:|---:|---:|---:|
| **XGBoost (Optuna TPE — elegido)** | **1.274** | **1.732** | **0.618** | **3.57×** |
| Random Forest (RandomizedSearchCV) | 1.289 | 1.747 | 0.611 | 3.63× |
| SVR (RBF — GridSearchCV) | 1.296 | 1.790 | 0.592 | 3.65× |
| Heurística (`1.96 × presupuesto`) | 1.508 | 2.039 | 0.470 | 4.52× |
| Baseline constante (mediana) | 2.300 | 2.819 | -0.013 | 9.97× |

- **Clasificación post-hoc en 4 bandas de taquilla (XGBoost):** **61.7%** de acierto exacto y **96.5%** de acierto dentro de `±1` categoría.
- **Brecha por disponibilidad de presupuesto (XGBoost):** `MAE = 1.131` (`~3.10×`) en películas con presupuesto informado (`2,320` casos) vs. `MAE = 1.556` (`~4.74×`) sin presupuesto informado (`1,174` casos).

---

## 4. Cómo reproducir el proyecto

### 1. Instalar dependencias
```bash
pip install -r requirements.txt
```

### 2. Ejecutar la notebook de modelado (usando `data/train.csv` y `data/test.csv` ya exportados por la notebook 01)
```bash
jupyter notebook notebooks/02_tp_final_aprendizaje_maquina.ipynb
```
O por línea de comandos:
```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 notebooks/02_tp_final_aprendizaje_maquina.ipynb
```

> Nota: se puede generar `data/train.csv` y `data/test.csv` desde cero ejecutando `notebooks/01_analisis_datos_preprocesamiento.ipynb`. El dataset  de Kaggle debe colocarse en la carpeta `notebooks/data_1M/`.
