import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional
from app.services.dataset_service import dataset_service
from app.utils.data_types import classify_column, sanitize_dict, sanitize_value

class StatisticsService:
    @staticmethod
    def get_all_descriptive_stats(dataset_id: str) -> Dict[str, Any]:
        session = dataset_service.get_session_or_404(dataset_id)
        df = session.active_df
        
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = [c for c in df.columns if c not in num_cols]
        
        numerical_summaries = []
        for col in num_cols:
            s = df[col].dropna()
            if len(s) == 0:
                continue
            
            mean_v = float(s.mean())
            std_v = float(s.std()) if len(s) > 1 else 0.0
            q1 = float(s.quantile(0.25))
            q2 = float(s.median())
            q3 = float(s.quantile(0.75))
            iqr = q3 - q1
            min_v = float(s.min())
            max_v = float(s.max())
            
            numerical_summaries.append({
                "column": col,
                "count": len(s),
                "missing": int(df[col].isna().sum()),
                "mean": round(mean_v, 4),
                "median": round(q2, 4),
                "std": round(std_v, 4),
                "variance": round(float(s.var()) if len(s) > 1 else 0.0, 4),
                "min": round(min_v, 4),
                "max": round(max_v, 4),
                "range": round(max_v - min_v, 4),
                "q1": round(q1, 4),
                "q2": round(q2, 4),
                "q3": round(q3, 4),
                "iqr": round(iqr, 4),
                "skewness": round(float(s.skew()) if len(s) > 2 else 0.0, 4),
                "kurtosis": round(float(s.kurt()) if len(s) > 3 else 0.0, 4),
                "cv": round((std_v / mean_v) if mean_v != 0 else 0.0, 4)
            })

        categorical_summaries = []
        for col in cat_cols:
            s = df[col].dropna().astype(str)
            if len(s) == 0:
                continue
            vc = s.value_counts()
            mode_val = vc.index[0] if len(vc) > 0 else None
            freqs = [
                {"category": str(k), "count": int(v), "percentage": round((v / len(s)) * 100, 2)}
                for k, v in vc.head(10).items()
            ]
            categorical_summaries.append({
                "column": col,
                "count": len(s),
                "missing": int(df[col].isna().sum()),
                "unique_count": int(s.nunique()),
                "mode": mode_val,
                "top_categories": freqs
            })

        return {
            "dataset_id": dataset_id,
            "numerical_columns": numerical_summaries,
            "categorical_columns": categorical_summaries
        }

statistics_service = StatisticsService()
