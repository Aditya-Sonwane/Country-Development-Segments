from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PowerTransformer

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "country_data.csv"
MODEL_PATH = ROOT / "models" / "model.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"
MODEL_VERSION = 1

FEATURES = ["child_mort", "exports", "health", "imports", "income", "inflation", "life_expec",
            "total_fer", "gdpp"]
LABELS = {
    "child_mort": "Child mortality", "exports": "Exports", "health": "Health spending",
    "imports": "Imports", "income": "Net income per person", "inflation": "Inflation",
    "life_expec": "Life expectancy", "total_fer": "Fertility rate", "gdpp": "GDP per capita",
}
SEGMENTS = ["Under-developed", "Developing", "Developed"]
VARIANCE_TARGET = 0.90


def load_data():
    return pd.read_csv(DATA_PATH)


def preprocess():
    """Yeo-Johnson removes skew (inflation and income are heavily skewed, some values are negative),
    then every indicator is standardised."""
    return PowerTransformer(method="yeo-johnson", standardize=True)


def build(n_components, k=3, seed=42):
    return Pipeline([("prep", preprocess()), ("pca", PCA(n_components, random_state=seed)),
                     ("km", KMeans(k, n_init=20, random_state=seed))])


def embed(model, frame):
    return model[:-1].transform(frame[FEATURES])


def distances(model, frame):
    Z = embed(model, frame)
    return np.linalg.norm(Z[:, None, :] - model.named_steps["km"].cluster_centers_[None], axis=2)
