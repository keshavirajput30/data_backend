import numpy as np
import pandas as pd
from typing import Any, Dict, List

def classify_column(series: pd.Series) -> str:
    """
    Classify column into: numerical, categorical, boolean, datetime, text, or id.
    """
    col_name = str(series.name).lower()
    
    # Check for ID columns
    if ("id" in col_name or col_name.endswith("_id") or col_name.startswith("id_")) and series.nunique() > 0.8 * len(series):
        return "id"

    # Datetime detection
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    
    # Check if object column might actually be datetime
    if series.dtype == "object":
        sample = series.dropna().head(20)
        if len(sample) > 0 and sample.astype(str).str.len().mean() < 35:
            try:
                pd.to_datetime(sample, errors="raise")
                return "datetime"
            except (ValueError, TypeError):
                pass

    # Boolean detection
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if series.nunique(dropna=True) == 2 and set(series.dropna().unique()).issubset({0, 1, "0", "1", True, False, "true", "false", "True", "False", "Yes", "No", "Y", "N"}):
        return "boolean"

    # Numerical
    if pd.api.types.is_numeric_dtype(series):
        # If discrete with very few values, could be categorical
        if series.nunique() <= 5 and len(series) > 30 and series.dtype in ["int64", "int32", "int16"]:
            return "categorical"
        return "numerical"

    # String / Text / Categorical
    if series.dtype == "object" or isinstance(series.dtype, pd.CategoricalDtype):
        unique_ratio = series.nunique() / max(len(series), 1)
        if unique_ratio < 0.25 or series.nunique() <= 20:
            return "categorical"
        avg_len = series.dropna().astype(str).str.len().mean() if len(series.dropna()) > 0 else 0
        if avg_len > 60:
            return "text"
        return "categorical"

    return "other"

def sanitize_value(val: Any) -> Any:
    """Ensure value is JSON serializable, replacing NaN, inf, timestamps, etc."""
    if val is None:
        return None
    if isinstance(val, (np.integer, int)):
        return int(val)
    if isinstance(val, (np.floating, float)):
        if np.isnan(val) or np.isinf(val):
            return None
        return float(val)
    if isinstance(val, (np.bool_, bool)):
        return bool(val)
    if isinstance(val, (pd.Timestamp, np.datetime64)):
        return str(val)
    if pd.isna(val):
        return None
    return val

def sanitize_dict(d: Dict[str, Any]) -> Dict[str, Any]:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out[k] = sanitize_dict(v)
        elif isinstance(v, list):
            out[k] = [sanitize_dict(item) if isinstance(item, dict) else sanitize_value(item) for item in v]
        else:
            out[k] = sanitize_value(v)
    return out

def df_to_records(df: pd.DataFrame, limit: int = 50) -> List[Dict[str, Any]]:
    records = df.head(limit).to_dict(orient="records")
    return [sanitize_dict(r) for r in records]
