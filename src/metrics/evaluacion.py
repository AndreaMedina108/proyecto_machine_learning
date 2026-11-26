from typing import Dict, Any
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    mean_squared_error,
    mean_absolute_error,
    r2_score,
)


def evaluar_clasificador(nombre: str, y_true, y_pred) -> Dict[str, Any]:
    return {
        "Modelo": nombre,
        "Accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "Precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "F1_Score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "Matriz_Confusion": confusion_matrix(y_true, y_pred),
    }


def evaluar_regresor(nombre: str, y_true, y_pred) -> Dict[str, Any]:
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "Modelo": nombre,
        "MSE": round(mse, 4),
        "RMSE": round(float(np.sqrt(mse)), 4),
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "R2": round(float(r2_score(y_true, y_pred)), 4),
    }


def graficar_matrices_confusion(resultados_clasif: list, columnas: int = 3) -> None:
    n_modelos = len(resultados_clasif)
    filas = int(np.ceil(n_modelos / columnas))
    fig, axes = plt.subplots(filas, columnas, figsize=(4.5 * columnas, 4 * filas))
    axes = np.array(axes).reshape(-1)

    for idx, res in enumerate(resultados_clasif):
        ax = axes[idx]
        cm = res["Matriz_Confusion"]
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=ax,
            xticklabels=["Eliminar (0)", "Conservar (1)"],
            yticklabels=["Eliminar (0)", "Conservar (1)"],
        )
        ax.set_title(f"{res['Modelo']}\nF1={res['F1_Score']:.3f} | Rec={res['Recall']:.3f}", fontsize=10)
        ax.set_xlabel("Predicción")
        ax.set_ylabel("Valor Real")

    for j in range(n_modelos, len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
    plt.show()


def graficar_comparacion_metricas(df_resultados: pd.DataFrame) -> None:
    df_plot = df_resultados.melt(
        id_vars="Modelo",
        value_vars=["Accuracy", "Precision", "Recall", "F1_Score"],
        var_name="Métrica",
        value_name="Valor",
    )
    plt.figure(figsize=(11, 5))
    sns.barplot(data=df_plot, x="Modelo", y="Valor", hue="Métrica", palette="viridis")
    plt.ylim(0, 1.08)
    plt.title("Comparación de Desempeño entre Modelos de Clasificación")
    plt.xticks(rotation=20, ha="right")
    plt.legend(loc="lower right")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.show()
