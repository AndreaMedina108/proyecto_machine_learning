# Proyecto_ML_Reduccion_Musical

## Integrantes

Andrea Medina

# Descripción

Proyecto modular en Python para comparar múltiples algoritmos clásicos de **Machine Learning** aplicados a la simplificación y análisis de dificultad de una canción polifónica compleja.

## Algoritmos y Técnicas Comparadas

- **Clasificación** (predecir si una nota debe conservarse `1` o eliminarse `0` en la reducción):
  - Regresión Logística (`LogisticRegression`)
  - k-Vecinos Más Cercanos (`KNeighborsClassifier`)
  - Árboles de Decisión (`DecisionTreeClassifier`)
  - Bosques Aleatorios (`RandomForestClassifier`)
- **Optimización de Hiperparámetros**:
  - Búsqueda en Malla (`GridSearchCV`)
  - Búsqueda Aleatoria (`RandomizedSearchCV`)
- **Regresión** (predecir el puntaje continuo de dificultad ergonómica `difficulty_score`):
  - Regresión Lineal (`LinearRegression`), comparada con kNN, Árbol Regresor y Random Forest Regresor.
- **Métricas de Evaluación**:
  - Clasificación: Matriz de Confusión, Accuracy, Precision, Recall y F1-Score.
  - Regresión: MSE, RMSE, MAE y $R^2$.

## Estructura del Proyecto

```text
Proyecto_ML_Reduccion_Musical/
├── data/
│   ├── __init__.py
│   ├── generador_cancion.py           # Función generadora de la canción compleja y dataset CSV
│   └── dataset_cancion_compleja.csv   # Dataset tabular generado
├── notebooks/
│   └── comparacion_modelos_ml.ipynb   # Cuaderno interactivo con entrenamiento, métricas y gráficas
├── src/
│   ├── __init__.py
│   ├── metrics/
│   │   ├── __init__.py
│   │   └── evaluacion.py              # Accuracy, Precision, Recall, F1, Matriz de Confusión, MSE, R2
│   ├── models/
│   │   ├── __init__.py
│   │   ├── clasificacion.py           # Regresión Logística, kNN, Árbol de Decisión, Random Forest
│   │   ├── regresion.py               # Regresión Lineal y regresores comparativos
│   │   └── optimizacion.py            # Grid Search y Random Search
│   └── utils/
│       ├── __init__.py
│       └── preprocesamiento.py        # División train/test y escalado estándar
├── .env                               # PYTHONPATH=. para VS Code
├── .gitignore
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Instalación y Uso en VS Code

1. Crear y activar el entorno virtual (Windows PowerShell):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Instalar las dependencias y el proyecto en modo editable:
   ```bash
   pip install -r requirements.txt
   pip install -e .
   ```

3. Abrir `notebooks/comparacion_modelos_ml.ipynb`, seleccionar el kernel `.venv` y ejecutar todas las celdas.
