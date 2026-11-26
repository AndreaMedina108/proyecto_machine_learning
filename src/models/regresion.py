from typing import Dict
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor


def obtener_modelos_regresion(random_state: int = 42) -> Dict[str, object]:
    return {
        "Regresión Lineal": LinearRegression(),
        "kNN Regresor (k=5)": KNeighborsRegressor(n_neighbors=5),
        "Árbol Regresor": DecisionTreeRegressor(max_depth=5, random_state=random_state),
        "Random Forest Regresor": RandomForestRegressor(n_estimators=100, max_depth=8, random_state=random_state),
    }


def entrenar_y_predecir_regresion(modelos: Dict[str, object], X_train, y_train, X_test) -> Dict[str, object]:
    predicciones = {}
    for nombre, modelo in modelos.items():
        modelo.fit(X_train, y_train)
        predicciones[nombre] = modelo.predict(X_test)
    return predicciones
