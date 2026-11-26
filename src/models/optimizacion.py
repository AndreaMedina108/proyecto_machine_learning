from typing import Tuple, Dict, Any
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier


def optimizar_con_grid_search(
    X_train,
    y_train,
    modelo_tipo: str = "knn",
    cv: int = 5,
    scoring: str = "f1",
) -> Tuple[object, Dict[str, Any], float]:
    if modelo_tipo == "knn":
        estimador = KNeighborsClassifier()
        param_grid = {
            "n_neighbors": [3, 5, 7, 9, 11, 15],
            "weights": ["uniform", "distance"],
            "metric": ["euclidean", "manhattan"],
        }
    elif modelo_tipo == "arbol":
        estimador = DecisionTreeClassifier(random_state=42)
        param_grid = {
            "max_depth": [3, 5, 7, 10, None],
            "min_samples_split": [2, 5, 10, 20],
            "criterion": ["gini", "entropy"],
        }
    else:
        raise ValueError("modelo_tipo debe ser 'knn' o 'arbol'.")

    grid = GridSearchCV(
        estimator=estimador,
        param_grid=param_grid,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)
    return grid.best_estimator_, grid.best_params_, round(float(grid.best_score_), 4)


def optimizar_con_random_search(
    X_train,
    y_train,
    n_iter: int = 20,
    cv: int = 5,
    scoring: str = "f1",
    random_state: int = 42,
) -> Tuple[object, Dict[str, Any], float]:
    estimador = RandomForestClassifier(random_state=random_state)
    param_dist = {
        "n_estimators": [50, 100, 150, 200, 250],
        "max_depth": [4, 6, 8, 12, None],
        "min_samples_split": [2, 5, 10, 15],
        "min_samples_leaf": [1, 2, 4, 6],
        "max_features": ["sqrt", "log2", None],
    }

    random_search = RandomizedSearchCV(
        estimator=estimador,
        param_distributions=param_dist,
        n_iter=n_iter,
        cv=cv,
        scoring=scoring,
        random_state=random_state,
        n_jobs=-1,
    )
    random_search.fit(X_train, y_train)
    return random_search.best_estimator_, random_search.best_params_, round(float(random_search.best_score_), 4)
