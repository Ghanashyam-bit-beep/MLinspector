import pandas as pd
from pathlib import Path

"""
df = pd.DataFrame({
    "Age": [22, 25, 28, 30, 35, 40, 45, 50, 55, 60],
    "Experience": [1, 2, 4, 5, 8, 12, 15, 20, 25, 30],
    "Salary": [25000, 28000, 32000, 35000, 42000, 55000, 65000, 80000, 95000, 150000],
    "Hours_Worked": [35, 38, 40, 42, 40, 45, 44, 48, 50, 60],
    "Performance_Score": [55, 60, 65, 68, 72, 78, 80, 85, 88, 95]
})
"""

def load_dataset(file_path: str) -> pd.DataFrame:
    """
    Loads a dataset from various file formats into a pandas DataFrame.
    Supports: .csv, .xlsx/.xls, .json, .parquet, .tsv
    """
    path = Path(file_path)
    suffix = path.suffix.lower()
    
    if suffix == ".csv":
        return pd.read_csv(path)
    elif suffix == ".tsv":
        return pd.read_csv(path, sep="\t")
    elif suffix in (".xlsx", ".xls"):
        return pd.read_excel(path)
    elif suffix == ".json":
        return pd.read_json(path)
    elif suffix == ".parquet":
        return pd.read_parquet(path)
    else:
        raise ValueError(f"Unsupported file format: '{suffix}'")

def missings_pattern(df : pd.DataFrame,threshold = 0.7):

    # Only consider columns that actually have SOME missing values —
    # correlation is meaningless/undefined for an all-False column (no variance)
    missing_matrix = df.isna()
    cols_with_missing = missing_matrix.columns[missing_matrix.any()]
    missing_matrix = missing_matrix[cols_with_missing]

    if missing_matrix.shape[1] < 2:
        return []

    patterns = []
    # Correlation between the boolean columns
    corr = missing_matrix.corr()

    for i,col1 in enumerate(missing_matrix.columns):
        for col2 in missing_matrix.columns[i+1:]:
            value = corr.loc[col1,col2]
            if pd.notna(value) and abs(value) >= threshold:
                patterns.append((col1,col2,round(value,2)))
    return patterns

def per_column_stats(df: pd.DataFrame):
    details = []

    for col in df.columns:
        is_numeric = pd.api.types.is_numeric_dtype(df[col])

        if is_numeric:
            skew = df[col].skew()
            if skew > 1:
                interpretation = "Highly right-skewed"
            elif skew > 0.5:
                interpretation = "Moderately right-skewed"
            elif skew < -1:
                interpretation = "Highly left-skewed"
            elif skew < -0.5:
                interpretation = "Moderately left-skewed"
            else:
                interpretation = "Approximately symmetric"

            data = {
                "Column": col,
                "Type": "numeric",
                "Mean": round(df[col].mean(), 3),
                "Median": df[col].median(),
                "Standard Deviation": round(df[col].std(), 3),
                "Minimum": df[col].min(),
                "Maximum": df[col].max(),
                "Skew": round(skew, 3),
                "Interpretation": interpretation,
            }
        else:
            unique_count = df[col].nunique()
            top_value = df[col].mode().iloc[0] if not df[col].mode().empty else None
            top_freq = (df[col] == top_value).sum() if top_value is not None else 0

            data = {
                "Column": col,
                "Type": "categorical",
                "Unique Values": unique_count,
                "Most Frequent Value": top_value,
                "Most Frequent Count": top_freq,
                "High Cardinality": unique_count > 50,  # flag, threshold is a judgment call
            }

        details.append(data)

    return details



def analyzer(file_path: str, target_column: str = None):
    if isinstance(file_path, str):
        df = load_dataset(file_path)
    elif isinstance(file_path, pd.DataFrame):
        df = file_path
    else:
        raise TypeError("`data` must be a file path (str) or a pandas DataFrame")
    
    data = {}

    data["Shape"] = df.shape
    data["Data Types"] = df.dtypes
    data["Memory Usage"] = df.memory_usage(deep=True)

    data["Missing Count"] = df.isna().sum()
    data["Missing %"] = (df.isna().mean() * 100).round(2)
    missing_sum = df.isna().sum()
    data["Most Empty Column"] = missing_sum.idxmax() if missing_sum.max() > 0 else None
    data["Missing Patterns"] = missings_pattern(df)

    data["Per Column Stats"] = per_column_stats(df)

    data["Target Column"] = target_column if target_column in df.columns else None

    corr_matrix = df.select_dtypes(include="number").corr()
    data["Correlation Matrix"] = corr_matrix
    if data["Target Column"] in corr_matrix.columns:
        data["Correlation with target"] = corr_matrix[data["Target Column"]].sort_values(ascending=False)
    else:
        data["Correlation with target"] = None

    return data

# analyser = analyzer(df)
# for key,value in analyser.items():
#     print(key,":\n",value,sep="")