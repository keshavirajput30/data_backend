from typing import Dict, Any, List, Optional
import pandas as pd
from app.utils.session_manager import session_manager, DatasetSession
from app.utils.data_types import classify_column, sanitize_dict, df_to_records, sanitize_value

class DatasetService:
    @staticmethod
    def get_session_or_404(dataset_id: str) -> DatasetSession:
        session = session_manager.get_session(dataset_id)
        if not session:
            raise ValueError(f"Dataset session '{dataset_id}' not found or expired.")
        return session

    @staticmethod
    def get_overview(dataset_id: str) -> Dict[str, Any]:
        session = DatasetService.get_session_or_404(dataset_id)
        df = session.active_df
        
        # Calculate summary statistics
        total_rows = len(df)
        total_cols = len(df.columns)
        
        col_classifications = {col: classify_column(df[col]) for col in df.columns}
        numerical_count = sum(1 for c, t in col_classifications.items() if t == "numerical")
        categorical_count = sum(1 for c, t in col_classifications.items() if t == "categorical")
        datetime_count = sum(1 for c, t in col_classifications.items() if t == "datetime")
        boolean_count = sum(1 for c, t in col_classifications.items() if t == "boolean")
        
        total_cells = total_rows * max(total_cols, 1)
        missing_cells = int(df.isna().sum().sum())
        missing_pct = round((missing_cells / max(total_cells, 1)) * 100, 2)
        
        dup_rows = int(df.duplicated().sum())
        dup_pct = round((dup_rows / max(total_rows, 1)) * 100, 2)
        
        mem_bytes = int(df.memory_usage(deep=True).sum())
        if mem_bytes < 1024 * 1024:
            mem_human = f"{mem_bytes / 1024:.1f} KB"
        else:
            mem_human = f"{mem_bytes / (1024 * 1024):.2f} MB"
            
        columns_info = []
        for col in df.columns:
            series = df[col]
            missing_count = int(series.isna().sum())
            non_null_count = total_rows - missing_count
            unique_count = int(series.nunique(dropna=True))
            sample_vals = [sanitize_value(v) for v in series.dropna().head(5).tolist()]
            
            columns_info.append({
                "name": col,
                "dtype": str(series.dtype),
                "classified_type": col_classifications[col],
                "non_null_count": non_null_count,
                "missing_count": missing_count,
                "missing_percentage": round((missing_count / max(total_rows, 1)) * 100, 2),
                "unique_count": unique_count,
                "unique_percentage": round((unique_count / max(total_rows, 1)) * 100, 2),
                "sample_values": sample_vals
            })

        return {
            "dataset_id": session.dataset_id,
            "name": session.name,
            "file_format": session.file_format,
            "row_count": total_rows,
            "column_count": total_cols,
            "numerical_columns_count": numerical_count,
            "categorical_columns_count": categorical_count,
            "datetime_columns_count": datetime_count,
            "boolean_columns_count": boolean_count,
            "missing_cells_count": missing_cells,
            "missing_cells_percentage": missing_pct,
            "duplicate_rows_count": dup_rows,
            "duplicate_rows_percentage": dup_pct,
            "memory_usage_bytes": mem_bytes,
            "memory_usage_human": mem_human,
            "created_at": session.created_at,
            "columns": columns_info
        }

    @staticmethod
    def get_preview(
        dataset_id: str,
        page: int = 1,
        page_size: int = 25,
        sort_column: Optional[str] = None,
        sort_direction: str = "asc",
        columns: Optional[List[str]] = None,
        search_query: Optional[str] = None
    ) -> Dict[str, Any]:
        session = DatasetService.get_session_or_404(dataset_id)
        df = session.active_df
        
        # Column filtering
        if columns:
            valid_cols = [c for c in columns if c in df.columns]
            if valid_cols:
                df = df[valid_cols]

        # Search query across string/categorical columns
        if search_query and search_query.strip():
            q = search_query.strip().lower()
            mask = pd.Series(False, index=df.index)
            for c in df.columns:
                mask = mask | df[c].astype(str).str.lower().str.contains(q, na=False)
            df = df[mask]

        # Sorting
        if sort_column and sort_column in df.columns:
            ascending = (sort_direction.lower() == "asc")
            df = df.sort_values(by=sort_column, ascending=ascending)

        total_rows = len(df)
        total_pages = max(1, (total_rows + page_size - 1) // page_size)
        start_idx = (page - 1) * page_size
        end_idx = start_idx + page_size
        page_df = df.iloc[start_idx:end_idx]

        return {
            "page": page,
            "page_size": page_size,
            "total_rows": total_rows,
            "total_pages": total_pages,
            "columns": list(df.columns),
            "rows": df_to_records(page_df, limit=page_size)
        }

dataset_service = DatasetService()
