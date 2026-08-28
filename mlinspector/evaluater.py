from .analyzer import load_dataset
from .trainer import (
    logistic_regression_training,
    linear_regression_training,
    lasso_training,
    ridge_training,
    decision_tree_classifier_training,
    decision_tree_regressor_training,
    random_forest_classifier_training,
    random_forest_regressor_training,
    gradient_boosting_classifier_training,
    gradient_boosting_regressor_training,
    knn_classifier_training,
    knn_regressor_training,
    svc_training,
    svr_training,
)

import pandas as pd
from sklearn.model_selection import train_test_split


def preprocess(df: pd.DataFrame, target: str) -> pd.DataFrame:
    df = df.copy()
    df = df.dropna(subset=[target])

    categorical_columns = [
        col for col in df.columns
        if col != target and not pd.api.types.is_numeric_dtype(df[col])
    ]

    for col in df.columns:
        if col == target:
            continue
        if df[col].isna().sum() == 0:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].median())
        else:
            mode_val = df[col].mode()
            if not mode_val.empty:
                df[col] = df[col].fillna(mode_val.iloc[0])

    df = pd.get_dummies(df, columns=categorical_columns, drop_first=True)

    return df


def evaluater(datas: str = None, target: str = None, model_type: str = "all") -> dict:
    if isinstance(datas, str):
        df = load_dataset(datas)
    elif isinstance(datas, pd.DataFrame):
        df = datas
    else:
        raise TypeError("`data` must be a file path (str) or a pandas DataFrame")

    if target is None or target not in df.columns:
        raise TypeError(f'Target {"" if target is None else target} not in the Dataframe')

    result = {}
    df = preprocess(df, target)
    X = df.drop(columns=[target])
    Y = df[target]
    x_train, x_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

    # decide task type from the target column
    is_classification = not pd.api.types.is_numeric_dtype(Y) or Y.nunique() <= 20

    classifiers = {
        "logistic_regression": logistic_regression_training,
        "decision_tree": decision_tree_classifier_training,
        "random_forest": random_forest_classifier_training,
        "gradient_boosting": gradient_boosting_classifier_training,
        "knn": knn_classifier_training,
        "svc": svc_training,
    }
    regressors = {
        "linear_regression": linear_regression_training,
        "lasso": lasso_training,
        "ridge": ridge_training,
        "decision_tree": decision_tree_regressor_training,
        "random_forest": random_forest_regressor_training,
        "gradient_boosting": gradient_boosting_regressor_training,
        "knn": knn_regressor_training,
        "svr": svr_training,
    }

    model_map = classifiers if is_classification else regressors

    if model_type != "all":
        if model_type not in model_map:
            raise ValueError(
                f"`model_type` '{model_type}' not valid for "
                f"{'classification' if is_classification else 'regression'}. "
                f"Choose from: {list(model_map.keys())}"
            )
        model_map = {model_type: model_map[model_type]}

    for name, train_fn in model_map.items():
        result[name] = train_fn(x_train, x_test, y_train, y_test)

    return result