"""Pipelines de modelo: pré-processamento + estimador."""
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import CATEGORICAL, NUMERIC

SEED = 42


def preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ]
    )


def candidates() -> dict[str, Pipeline]:
    """Três modelos comparados: um linear (interpretável) e dois de árvores."""
    return {
        "regressao_logistica": Pipeline(
            [("prep", preprocessor()),
             ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))]
        ),
        "random_forest": Pipeline(
            [("prep", preprocessor()),
             ("clf", RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                            class_weight="balanced", random_state=SEED,
                                            n_jobs=-1))]
        ),
        "gradient_boosting": Pipeline(
            [("prep", preprocessor()),
             ("clf", GradientBoostingClassifier(random_state=SEED))]
        ),
    }
