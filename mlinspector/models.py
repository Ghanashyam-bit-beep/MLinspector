from sklearn.linear_model import LinearRegression, Lasso, Ridge, LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor,
    GradientBoostingClassifier, GradientBoostingRegressor
)
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR

CLASSIFICATION_MODELS = {
    "logistic_regression": LogisticRegression,
    "knn": KNeighborsClassifier,
    "decision_tree": DecisionTreeClassifier,
    "random_forest": RandomForestClassifier,
    "gradient_boosting": GradientBoostingClassifier,
    "svc": SVC,
}

REGRESSION_MODELS = {
    "linear_regression": LinearRegression,
    "ridge": Ridge,
    "lasso": Lasso,
    "knn": KNeighborsRegressor,
    "decision_tree": DecisionTreeRegressor,
    "random_forest": RandomForestRegressor,
    "gradient_boosting": GradientBoostingRegressor,
    "svr": SVR
}


def available_models(model_type: str = "all") -> dict:
    model_type = model_type.lower()

    if model_type == "classification":
        return CLASSIFICATION_MODELS
    elif model_type == "regression":
        return REGRESSION_MODELS
    elif model_type == "all":
        all_models = {
            **{f"{k}_clf": v for k, v in CLASSIFICATION_MODELS.items()},
            **{f"{k}_reg": v for k, v in REGRESSION_MODELS.items()},
        }
        return all_models
    else:
        raise ValueError(
            f"Invalid model_type '{model_type}'. "
            "Choose from 'classification', 'regression', or 'all'."
        )