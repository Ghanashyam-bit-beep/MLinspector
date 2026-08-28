import numpy as np
import pandas as pd
import warnings

from .models import available_models
from .analyzer import analyzer
from .evaluater import evaluater
from .recommender import recommend_model

class MLinspector():
    def __init__(self):
        self.target = None
        self.report = None

    def zoo(self,model_type : str = "all"):
        """
            Returns the models available in modelscout.
        
            Parameters
            ----------
            model_type : str
                One of "classification", "regression", or "all" (default).
        
            Returns
            -------
            list
                List of model name -> sklearn class. If model_type is "all",
                returns list of specified Model Type.
        """
        modelss = available_models(model_type)
        if model_type == "all":
            warnings.warn(
                "Model names include _clf/_reg suffixes here but evaluate() "
                "does not expect them — strip the suffix before passing to evaluate().",
                UserWarning
            )
        return list(modelss.keys())

    def evaluate(self,df : pd.DataFrame = None,target :str = None,model_type : str = "all"):
        """
            Run one or more ML models on a dataset and return their trained results.

            Loads the dataset (from a file path or an existing DataFrame), preprocesses
            it (drops rows missing the target, imputes missing values, one-hot encodes
            categorical columns), splits it into train/test sets, then trains either
            all applicable models or a single specified model depending on whether the
            target column looks like a classification or regression problem.

            Parameters
            ----------
            data : str or pd.DataFrame
                Path to a dataset file (passed to `load_dataset`) or an already-loaded
                pandas DataFrame.
            target : str
                Name of the target column to predict. Must exist in `data`'s columns.
            model_type : str, default "all"
                Which model to train. Use "all" to train every model applicable to
                the detected task type (classification or regression), or pass a
                specific model key (e.g. "random_forest", "logistic_regression") to
                train only that one.

            Returns
            -------
            dict
                A dict keyed by model name, where each value is that model's training
                result dict, e.g. {"metrics": {...}, "y_pred": [...], "task_type": "classification"}.

            Raises
            ------
            TypeError
                If `data` is not a str or DataFrame, or if `target` is missing or not
                a column in the dataset.
            ValueError
                If `model_type` is not "all" and not a valid model for the detected
                task type.
        """
        if df is None:
            raise TypeError("Expected data, but received NoneType.")

        evaluated = evaluater(df,target,model_type)
        return evaluated
        

    def analyze(self,df = None,target = None) -> dict:
        """

        Analyzes a dataset and returns a detailed profile report.

        Loads the dataset (from a file path or an existing DataFrame), then

        computes structural info, missing-data statistics, per-column stats,

        and correlation with the target column (if numeric).

        Parameters

        ----------

        data : str or pandas.DataFrame

            Path to a dataset file (.csv, .tsv, .xlsx, .xls, .json, .parquet),

            or an already-loaded pandas DataFrame.

        target_column : str, optional

            Name of the column to treat as the prediction target. Used for

            correlation analysis. If not provided, or not found in the

            dataset, target-related fields in the result will be None.

        Returns

        -------

        dict

            Dictionary containing the following keys:

            - "Shape" : tuple of (n_rows, n_columns)

            - "Data Types" : pandas.Series of column dtypes

            - "Memory Usage" : pandas.Series of per-column memory usage (bytes)

            - "Missing Count" : pandas.Series of missing value counts per column

            - "Missing %" : pandas.Series of missing value percentages per column

            - "Most Empty Column" : str or None, name of column with most missing values

            - "Missing Patterns" : list of (col1, col2, correlation) tuples for

            columns whose missingness is correlated above the threshold

            - "Per Column Stats" : list of dicts, one per column, with numeric

            stats (mean/median/std/skew) or categorical stats (unique/mode)

            - "Target Column" : str or None, the validated target column name

            - "Correlation Matrix" : pandas.DataFrame, correlation between

            numeric columns

            - "Correlation with target" : pandas.Series or None, correlation

            of each numeric column with the target column

        Raises

        ------

        TypeError

            If `data` is neither a string file path nor a pandas DataFrame.

        Examples

        --------

        >>> result = analyzer("dataset.csv", target_column="Salary")

        >>> result["Shape"]

        (10, 5)

        """
        if df is None:
            raise TypeError("Expected data, but received NoneType.")
        self.target = target
        self.report = analyzer(df,target)
        return self.report
            

    def recommend(self,df : pd.DataFrame,target :str = None,model_type : str = "all"):
        """
            Run evaluater() on the dataset and recommend the best-performing model.
        
            Uses accuracy as the ranking metric for classification tasks and R^2 for
            regression tasks (both metrics are already computed inside trainer.py's
            training functions).
        
            Parameters
            ----------
            df : str or pd.DataFrame
                Path to a dataset file or an already-loaded DataFrame (passed through
                to evaluater()).
            target : str
                Name of the target column to predict.
            model_type : str, default "all"
                Passed through to evaluater(); "all" compares every model applicable
                to the detected task type.
        
            Returns
            -------
            dict
                {
                    "best_model": <model name>,
                    "best_score": <metric value>,
                    "metric_used": "accuracy" | "r2",
                    "task_type": "classification" | "regression",
                    "ranking": [(model_name, score), ...] sorted best to worst,
                    "all_results": <full evaluater() output>
                }
            """
        if df is None:
            raise TypeError("Expected data, but received NoneType.")
        recommender = recommend_model(df,target,model_type)
        return recommender