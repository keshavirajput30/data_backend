import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional
from app.services.dataset_service import dataset_service
from app.utils.data_types import classify_column, sanitize_dict, sanitize_value

class ProfilingService:
    @staticmethod
    def get_column_profile(dataset_id: str, column_name: str) -> Dict[str, Any]:
        session = dataset_service.get_session_or_404(dataset_id)
        df = session.active_df
        if column_name not in df.columns:
            raise ValueError(f"Column '{column_name}' not found in dataset.")
        
        series = df[column_name]
        classified_type = classify_column(series)
        total_count = len(series)
        missing_count = int(series.isna().sum())
        missing_pct = round((missing_count / max(total_count, 1)) * 100, 2)
        unique_count = int(series.nunique(dropna=True))
        unique_pct = round((unique_count / max(total_count, 1)) * 100, 2)
        
        profile = {
            "name": column_name,
            "dtype": str(series.dtype),
            "classified_type": classified_type,
            "total_count": total_count,
            "missing_count": missing_count,
            "missing_percentage": missing_pct,
            "unique_count": unique_count,
            "unique_percentage": unique_pct,
            "details": {}
        }

        # 1. Numerical profiling
        if classified_type == "numerical" or pd.api.types.is_numeric_dtype(series):
            clean_s = pd.to_numeric(series.dropna(), errors="coerce").dropna()
            if len(clean_s) > 0:
                mean_val = float(clean_s.mean())
                median_val = float(clean_s.median())
                mode_vals = clean_s.mode()
                mode_val = float(mode_vals.iloc[0]) if len(mode_vals) > 0 else None
                std_val = float(clean_s.std()) if len(clean_s) > 1 else 0.0
                var_val = float(clean_s.var()) if len(clean_s) > 1 else 0.0
                min_val = float(clean_s.min())
                max_val = float(clean_s.max())
                range_val = max_val - min_val
                
                q1 = float(clean_s.quantile(0.25))
                q2 = median_val
                q3 = float(clean_s.quantile(0.75))
                iqr = q3 - q1
                
                # Outlier detection via IQR
                lower_bound = q1 - 1.5 * iqr
                upper_bound = q3 + 1.5 * iqr
                outliers = clean_s[(clean_s < lower_bound) | (clean_s > upper_bound)]
                outlier_count = len(outliers)
                outlier_pct = round((outlier_count / len(clean_s)) * 100, 2)
                
                skew = float(clean_s.skew()) if len(clean_s) > 2 else 0.0
                kurt = float(clean_s.kurt()) if len(clean_s) > 3 else 0.0
                cv = (std_val / mean_val) if mean_val != 0 else 0.0
                
                # Histogram bins (20 bins)
                counts, bin_edges = np.histogram(clean_s, bins=min(20, max(5, unique_count)))
                hist_data = []
                for i in range(len(counts)):
                    hist_data.append({
                        "bin_start": round(float(bin_edges[i]), 2),
                        "bin_end": round(float(bin_edges[i+1]), 2),
                        "label": f"{round(float(bin_edges[i]), 1)} - {round(float(bin_edges[i+1]), 1)}",
                        "count": int(counts[i])
                    })

                profile["details"] = {
                    "mean": round(mean_val, 4),
                    "median": round(median_val, 4),
                    "mode": round(mode_val, 4) if mode_val is not None else None,
                    "std": round(std_val, 4),
                    "variance": round(var_val, 4),
                    "min": round(min_val, 4),
                    "max": round(max_val, 4),
                    "range": round(range_val, 4),
                    "q1": round(q1, 4),
                    "q2": round(q2, 4),
                    "q3": round(q3, 4),
                    "iqr": round(iqr, 4),
                    "skewness": round(skew, 4),
                    "kurtosis": round(kurt, 4),
                    "coefficient_of_variation": round(cv, 4),
                    "outlier_count": outlier_count,
                    "outlier_percentage": outlier_pct,
                    "outlier_bounds": {"lower": round(lower_bound, 4), "upper": round(upper_bound, 4)},
                    "histogram": hist_data,
                    "boxplot": {
                        "min": round(min_val, 2),
                        "q1": round(q1, 2),
                        "median": round(median_val, 2),
                        "q3": round(q3, 2),
                        "max": round(max_val, 2),
                        "lower_whisker": round(max(min_val, lower_bound), 2),
                        "upper_whisker": round(min(max_val, upper_bound), 2),
                        "outlier_samples": [round(float(v), 2) for v in outliers.head(10).tolist()]
                    }
                }

        # 2. Categorical profiling
        elif classified_type in ["categorical", "boolean", "text", "id"]:
            clean_s = series.dropna().astype(str)
            if len(clean_s) > 0:
                val_counts = clean_s.value_counts()
                mode_val = val_counts.index[0] if len(val_counts) > 0 else None
                top_n = val_counts.head(15)
                
                frequencies = [
                    {
                        "category": str(cat),
                        "count": int(cnt),
                        "percentage": round((int(cnt) / len(clean_s)) * 100, 2)
                    }
                    for cat, cnt in top_n.items()
                ]
                
                # Rare categories (< 2% frequency)
                rare_threshold = 0.02 * len(clean_s)
                rare_cats = val_counts[val_counts < rare_threshold]
                
                profile["details"] = {
                    "mode": mode_val,
                    "frequencies": frequencies,
                    "top_categories_count": len(top_n),
                    "rare_categories_count": len(rare_cats),
                    "rare_categories": [str(c) for c in rare_cats.index[:10].tolist()]
                }

        # 3. Datetime profiling
        elif classified_type == "datetime":
            dt_s = pd.to_datetime(series.dropna(), errors="coerce").dropna()
            if len(dt_s) > 0:
                min_date = dt_s.min()
                max_date = dt_s.max()
                date_range_days = (max_date - min_date).days
                profile["details"] = {
                    "min_date": str(min_date),
                    "max_date": str(max_date),
                    "date_range_days": date_range_days,
                    "date_range_human": f"{date_range_days} days"
                }

        return sanitize_dict(profile)

    @staticmethod
    def get_full_profile(dataset_id: str) -> Dict[str, Any]:
        session = dataset_service.get_session_or_404(dataset_id)
        df = session.active_df
        profiles = [ProfilingService.get_column_profile(dataset_id, col) for col in df.columns]
        return {
            "dataset_id": dataset_id,
            "total_columns": len(df.columns),
            "columns": profiles
        }

    @staticmethod
    def get_data_quality(dataset_id: str) -> Dict[str, Any]:
        session = dataset_service.get_session_or_404(dataset_id)
        df = session.active_df
        
        total_rows = len(df)
        total_cols = len(df.columns)
        total_cells = total_rows * max(total_cols, 1)
        
        # Missing values by column
        missing_by_col = []
        for col in df.columns:
            m_cnt = int(df[col].isna().sum())
            if m_cnt > 0:
                missing_by_col.append({
                    "column": col,
                    "missing_count": m_cnt,
                    "missing_percentage": round((m_cnt / max(total_rows, 1)) * 100, 2)
                })
        missing_by_col.sort(key=lambda x: x["missing_count"], reverse=True)
        
        # Duplicate rows
        dup_count = int(df.duplicated().sum())
        dup_pct = round((dup_count / max(total_rows, 1)) * 100, 2)
        
        # Outlier counts across numerical columns
        outliers_by_col = []
        for col in df.select_dtypes(include=[np.number]).columns:
            s = df[col].dropna()
            if len(s) > 10:
                q1 = s.quantile(0.25)
                q3 = s.quantile(0.75)
                iqr = q3 - q1
                if iqr > 0:
                    cnt = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
                    if cnt > 0:
                        outliers_by_col.append({
                            "column": col,
                            "outlier_count": cnt,
                            "outlier_percentage": round((cnt / len(s)) * 100, 2)
                        })
        
        # Overall quality score (0-100)
        missing_cells = int(df.isna().sum().sum())
        completeness = max(0, 100 - (missing_cells / max(total_cells, 1)) * 100)
        uniqueness = max(0, 100 - (dup_count / max(total_rows, 1)) * 100)
        overall_score = round(0.6 * completeness + 0.4 * uniqueness, 1)

        return {
            "overall_quality_score": overall_score,
            "total_rows": total_rows,
            "total_columns": total_cols,
            "missing_cells_total": missing_cells,
            "missing_by_column": missing_by_col,
            "duplicate_rows_count": dup_count,
            "duplicate_rows_percentage": dup_pct,
            "outliers_by_column": outliers_by_col
        }

profiling_service = ProfilingService()
