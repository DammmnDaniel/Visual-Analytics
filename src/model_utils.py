from pathlib import Path
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "2_processed" / "training_data_final.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "xgboost_classifier.pkl"

# Columnas que NO deben entrar como features
COLS_TO_DROP = ['label', 'original_id', 'text_snippet', 'article', 'title_ref']


def load_dataset() -> pd.DataFrame:
    """Carga el CSV procesado con las métricas lingüísticas."""
    df = pd.read_csv(DATA_PATH)
    return df


def get_X_y(df: pd.DataFrame):
    """Separa features X y etiqueta y, limpiando columnas numéricas mal guardadas."""
    cols_to_drop_existing = [c for c in COLS_TO_DROP if c in df.columns]
    X = df.drop(cols_to_drop_existing, axis=1).copy()
    y = df["label"]

    # Forzar columnas numéricas (limpiar strings tipo "[4.9993747E-1]")
    for col in X.columns:
        if X[col].dtype == "object":
            # Quitamos corchetes si los hay
            X[col] = (
                X[col]
                .astype(str)
                .str.strip()
                .str.replace("[", "", regex=False)
                .str.replace("]", "", regex=False)
            )
            # Intentamos convertir a número; lo que no se pueda será NaN
            X[col] = pd.to_numeric(X[col], errors="coerce")

    return X, y


def load_model():
    """Carga el modelo XGBoost entrenado desde models/xgboost_classifier.pkl."""
    model = joblib.load(MODEL_PATH)
    return model


def get_train_test_split(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """
    Devuelve X_train, X_test, y_train, y_test con estratificación por label.
    Se usa solo para evaluar y calcular SHAP, no para re-entrenar.
    """
    from sklearn.model_selection import train_test_split

    X, y = get_X_y(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test


def get_feature_means_by_label(df: pd.DataFrame):
    """
    Devuelve dos diccionarios:
      - medias_humano
      - medias_ia
    para todas las columnas numéricas (sirve luego para el simulador).
    """
    numeric_cols = df.select_dtypes(include="number").columns
    numeric_cols = [c for c in numeric_cols if c not in ["label", "original_id"]]

    df_h = df[df["label"] == 0]
    df_ai = df[df["label"] == 1]

    medias_h = df_h[numeric_cols].mean().to_dict()
    medias_ai = df_ai[numeric_cols].mean().to_dict()
    return medias_h, medias_ai
