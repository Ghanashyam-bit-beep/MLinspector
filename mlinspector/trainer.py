from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Lasso, Ridge, LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor,
    GradientBoostingClassifier, GradientBoostingRegressor
)
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    r2_score, mean_squared_error, mean_absolute_error
)


# ---------- shared helpers ----------

def _scale_data(x_train, x_test):
    """Fit scaler on train, apply to both."""
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)
    return x_train_scaled, x_test_scaled, scaler


def _classification_metrics(y_test, y_pred):
    return {
        "accuracy": round(accuracy_score(y_test, y_pred),4),
        "precision": round(precision_score(y_test, y_pred, average="weighted", zero_division=0),4),
        "recall": round(recall_score(y_test, y_pred, average="weighted", zero_division=0),4),
        "f1": round(f1_score(y_test, y_pred, average="weighted", zero_division=0),4),
    }


def _regression_metrics(y_test, y_pred):
    return {
        "r2": round(r2_score(y_test, y_pred),4),
        "mse": round(mean_squared_error(y_test, y_pred),4),
        "mae": round(mean_absolute_error(y_test, y_pred),4)
    }


def _train_classifier(model, x_train, x_test, y_train, y_test):
    x_train_s, x_test_s, scaler = _scale_data(x_train, x_test)
    model.fit(x_train_s, y_train)
    y_pred = model.predict(x_test_s)
    return {
        "y_pred": y_pred,
        "metrics": _classification_metrics(y_test, y_pred),
        "task_type": "classification",
    }


def _train_regressor(model, x_train, x_test, y_train, y_test):
    x_train_s, x_test_s, scaler = _scale_data(x_train, x_test)
    model.fit(x_train_s, y_train)
    y_pred = model.predict(x_test_s)
    return {
        "y_pred": y_pred,
        "metrics": _regression_metrics(y_test, y_pred),
        "task_type": "regression",
    }


# ---------- linear models ----------

def logistic_regression_training(x_train, x_test, y_train, y_test):
    return _train_classifier(LogisticRegression(), x_train, x_test, y_train, y_test)


def linear_regression_training(x_train, x_test, y_train, y_test):
    return _train_regressor(LinearRegression(), x_train, x_test, y_train, y_test)


def lasso_training(x_train, x_test, y_train, y_test, alpha=1.0):
    return _train_regressor(Lasso(alpha=alpha), x_train, x_test, y_train, y_test)


def ridge_training(x_train, x_test, y_train, y_test, alpha=1.0):
    return _train_regressor(Ridge(alpha=alpha), x_train, x_test, y_train, y_test)


# ---------- tree-based models ----------

def decision_tree_classifier_training(x_train, x_test, y_train, y_test):
    return _train_classifier(DecisionTreeClassifier(), x_train, x_test, y_train, y_test)


def decision_tree_regressor_training(x_train, x_test, y_train, y_test):
    return _train_regressor(DecisionTreeRegressor(), x_train, x_test, y_train, y_test)


def random_forest_classifier_training(x_train, x_test, y_train, y_test):
    return _train_classifier(RandomForestClassifier(), x_train, x_test, y_train, y_test)


def random_forest_regressor_training(x_train, x_test, y_train, y_test):
    return _train_regressor(RandomForestRegressor(), x_train, x_test, y_train, y_test)


def gradient_boosting_classifier_training(x_train, x_test, y_train, y_test):
    return _train_classifier(GradientBoostingClassifier(), x_train, x_test, y_train, y_test)


def gradient_boosting_regressor_training(x_train, x_test, y_train, y_test):
    return _train_regressor(GradientBoostingRegressor(), x_train, x_test, y_train, y_test)


# ---------- instance-based models ----------

def knn_classifier_training(x_train, x_test, y_train, y_test, n_neighbors=5):
    return _train_classifier(
        KNeighborsClassifier(n_neighbors=n_neighbors), x_train, x_test, y_train, y_test
    )


def knn_regressor_training(x_train, x_test, y_train, y_test, n_neighbors=5):
    return _train_regressor(
        KNeighborsRegressor(n_neighbors=n_neighbors), x_train, x_test, y_train, y_test
    )


# ---------- support vector machines ----------

def svc_training(x_train, x_test, y_train, y_test):
    return _train_classifier(SVC(), x_train, x_test, y_train, y_test)


def svr_training(x_train, x_test, y_train, y_test):
    return _train_regressor(SVR(), x_train, x_test, y_train, y_test)