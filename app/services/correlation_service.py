import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, Any, List, Optional
from app.services.dataset_service import dataset_service

class CorrelationService:
    @staticmethod
    def calculate_correlations(
        dataset_id: str,
        method: str = "pearson",
        columns: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        session = dataset_service.get_session_or_404(dataset_id)
        df = session.active_df
        
        # Select numeric columns
        num_df = df.select_dtypes(include=[np.number])
        if columns:
            valid_cols = [c for c in columns if c in num_df.columns]
            if len(valid_cols) >= 2:
                num_df = num_df[valid_cols]

        # Filter out constant columns with 0 variance
        varying_cols = [c for c in num_df.columns if num_df[c].nunique(dropna=True) > 1]
        if len(varying_cols) < 2:
            return {
                "method": method,
                "columns": [],
                "matrix": [],
                "p_value_matrix": [],
                "strong_positive": [],
                "strong_negative": [],
                "moderate": []
            }
        
        num_df = num_df[varying_cols]
        col_names = list(num_df.columns)
        n = len(col_names)
        
        corr_matrix: List[List[Optional[float]]] = [[1.0 if i == j else None for j in range(n)] for i in range(n)]
        p_matrix: List[List[Optional[float]]] = [[0.0 if i == j else None for j in range(n)] for i in range(n)]
        
        strong_pos = []
        strong_neg = []
        moderate = []

        for i in range(n):
            for j in range(i + 1, n):
                c1, c2 = col_names[i], col_names[j]
                paired = num_df[[c1, c2]].dropna()
                if len(paired) > 2:
                    try:
                        if method == "spearman":
                            r, p = stats.spearmanr(paired[c1], paired[c2])
                        else:
                            r, p = stats.pearsonr(paired[c1], paired[c2])
                        
                        r_val = round(float(r), 4) if not np.isnan(r) else 0.0
                        p_val = round(float(p), 5) if not np.isnan(p) else 1.0
                        
                        corr_matrix[i][j] = r_val
                        corr_matrix[j][i] = r_val
                        p_matrix[i][j] = p_val
                        p_matrix[j][i] = p_val

                        entry = {
                            "column1": c1,
                            "column2": c2,
                            "correlation": r_val,
                            "p_value": p_val,
                            "significant": p_val < 0.05
                        }
                        
                        if r_val >= 0.7:
                            strong_pos.append(entry)
                        elif r_val <= -0.7:
                            strong_neg.append(entry)
                        elif abs(r_val) >= 0.3:
                            moderate.append(entry)
                    except Exception:
                        corr_matrix[i][j] = 0.0
                        corr_matrix[j][i] = 0.0
                        p_matrix[i][j] = 1.0
                        p_matrix[j][i] = 1.0

        strong_pos.sort(key=lambda x: x["correlation"], reverse=True)
        strong_neg.sort(key=lambda x: x["correlation"])
        moderate.sort(key=lambda x: abs(x["correlation"]), reverse=True)

        return {
            "method": method,
            "columns": col_names,
            "matrix": corr_matrix,
            "p_value_matrix": p_matrix,
            "strong_positive": strong_pos,
            "strong_negative": strong_neg,
            "moderate": moderate
        }

correlation_service = CorrelationService()
