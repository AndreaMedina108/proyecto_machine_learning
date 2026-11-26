from typing import Dict
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier


def obtener_modelos_clasificacion_base(random_state: int = 42) -> Dict[str, object]:
    return {
        "Regresión Logística": LogisticRegression(max_iter=1000, random_state=random_state),
        "kNN (k=5)": KNeighborsClassifier(n_neighbors=5),
        "Árbol de Decisión": DecisionTreeClassifier(max_depth=5, random_state=random_state),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=8, random_state=random_state),
    }


def entrenar_y_predecir_clasificacion(modelos: Dict[str, object], X_train, y_train, X_test) -> Dict[str, object]:
    predicciones = {}
    for nombre, modelo in modelos.items():
        modelo.fit(X_train, y_train)
        predicciones[nombre] = modelo.predict(X_test)
    return predicciones
