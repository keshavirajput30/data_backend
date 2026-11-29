import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional
from app.services.dataset_service import dataset_service
from app.utils.data_types import df_to_records, sanitize_dict

class CleaningService:
    @staticmethod
    def get_history(dataset_id: str) -> List[Dict[str, Any]]:
        session = dataset_service.get_session_or_404(dataset_id)
        return [
            {
                "action_id": h["action_id"],
                "action_type": h["action_type"],
                "timestamp": h["timestamp"],
                "details": h["details"]
            }
            for h in session.history
        ]

    @staticmethod
    def undo(dataset_id: str) -> Dict[str, Any]:
        session = dataset_service.get_session_or_404(dataset_id)
        last_action = session.undo()
        if not last_action:
            return {"success": False, "message": "No actions to undo."}
        
        return {
            "success": True,
            "message": f"Undid operation: {last_action['action_type']}",
            "rows_after": len(session.active_df),
            "cols_after": len(session.active_df.columns),
            "preview_rows": df_to_records(session.active_df, limit=10)
        }

    @staticmethod
    def reset(dataset_id: str) -> Dict[str, Any]:
        session = dataset_service.get_session_or_404(dataset_id)
        session.reset_to_original()
        return {
            "success": True,
            "message": "Reset dataset to its original imported state.",
            "rows_after": len(session.active_df),
            "cols_after": len(session.active_df.columns),
            "preview_rows": df_to_records(session.active_df, limit=10)
        }

    @staticmethod
    def clean_missing_values(
        dataset_id: str,
        action: str,
        columns: Optional[List[str]] = None,
        strategy: Optional[str] = None,
        fill_value: Optional[Any] = None,
        preview_only: bool = False
    ) -> Dict[str, Any]:
        session = dataset_service.get_session_or_404(dataset_id)
        df = session.active_df.copy()
        rows_before, cols_before = len(df), len(df.columns)
        target_cols = [c for c in (columns or df.columns) if c in df.columns]

        if action == "drop_rows":
            initial_count = len(df)
            df = df.dropna(subset=target_cols)
            affected = initial_count - len(df)
            msg = f"Dropped {affected} rows containing missing values in {len(target_cols)} column(s)."

        elif action == "drop_columns":
            initial_cols = len(df.columns)
            df = df.drop(columns=target_cols)
            affected = initial_cols - len(df.columns)
            msg = f"Dropped {affected} column(s): {', '.join(target_cols)}."

        elif action == "impute":
            affected = 0
            for col in target_cols:
                m_count = int(df[col].isna().sum())
                if m_count == 0:
                    continue
                affected += m_count

                if strategy == "mean":
                    if pd.api.types.is_numeric_dtype(df[col]):
                        df[col] = df[col].fillna(df[col].mean())
                elif strategy == "median":
                    if pd.api.types.is_numeric_dtype(df[col]):
                        df[col] = df[col].fillna(df[col].median())
                elif strategy == "mode":
                    mode_vals = df[col].mode()
                    if len(mode_vals) > 0:
                        df[col] = df[col].fillna(mode_vals.iloc[0])
                elif strategy == "constant":
                    df[col] = df[col].fillna(fill_value)
                elif strategy == "ffill":
                    df[col] = df[col].ffill()
                elif strategy == "bfill":
                    df[col] = df[col].bfill()
            
            msg = f"Imputed {affected} missing cell(s) across {len(target_cols)} column(s) using strategy '{strategy}'."
        else:
            raise ValueError(f"Unknown missing values action: '{action}'")

        if not preview_only:
            session.record_action(
                action_type=f"Missing Values: {action}",
                details={"action": action, "columns": target_cols, "strategy": strategy, "affected": affected},
                previous_df=session.active_df
            )
            session.active_df = df

        return {
            "success": True,
            "action": action,
            "message": msg,
            "rows_before": rows_before,
            "rows_after": len(df),
            "cols_before": cols_before,
            "cols_after": len(df.columns),
            "affected_count": affected,
            "preview_rows": df_to_records(df, limit=10)
        }

    @staticmethod
    def clean_duplicates(
        dataset_id: str,
        columns: Optional[List[str]] = None,
        keep: str = "first",
        preview_only: bool = False
    ) -> Dict[str, Any]:
        session = dataset_service.get_session_or_404(dataset_id)
        df = session.active_df.copy()
        rows_before = len(df)
        subset = [c for c in columns if c in df.columns] if columns else None

        keep_val = False if keep == "none" else keep
        initial_count = len(df)
        df = df.drop_duplicates(subset=subset, keep=keep_val)
        affected = initial_count - len(df)
        msg = f"Removed {affected} duplicate row(s)."

        if not preview_only:
            session.record_action(
                action_type="Remove Duplicates",
                details={"columns": subset, "keep": keep, "removed_count": affected},
                previous_df=session.active_df
            )
            session.active_df = df

        return {
            "success": True,
            "action": "remove_duplicates",
            "message": msg,
            "rows_before": rows_before,
            "rows_after": len(df),
            "cols_before": len(df.columns),
            "cols_after": len(df.columns),
            "affected_count": affected,
            "preview_rows": df_to_records(df, limit=10)
        }

    @staticmethod
    def clean_outliers(
        dataset_id: str,
        column: str,
        method: str = "iqr",
        threshold: float = 1.5,
        action: str = "remove",
        preview_only: bool = False
    ) -> Dict[str, Any]:
        session = dataset_service.get_session_or_404(dataset_id)
        df = session.active_df.copy()
        if column not in df.columns:
            raise ValueError(f"Column '{column}' not found.")
        
        s = pd.to_numeric(df[column], errors="coerce")
        rows_before = len(df)

        if method == "iqr":
            q1 = s.quantile(0.25)
            q3 = s.quantile(0.75)
            iqr = q3 - q1
            lower_bound = q1 - threshold * iqr
            upper_bound = q3 + threshold * iqr
        elif method == "zscore":
            mean = s.mean()
            std = s.std()
            if std == 0:
                lower_bound, upper_bound = mean, mean
            else:
                lower_bound = mean - threshold * std
                upper_bound = mean + threshold * std
        else:
            raise ValueError(f"Unknown outlier detection method: '{method}'")

        outlier_mask = (s < lower_bound) | (s > upper_bound)
        outlier_count = int(outlier_mask.sum())

        if action == "remove":
            df = df[~outlier_mask]
            affected = outlier_count
            msg = f"Removed {affected} outlier row(s) in column '{column}'."
        elif action == "cap":
            df[column] = s.clip(lower=lower_bound, upper=upper_bound)
            affected = outlier_count
            msg = f"Capped {affected} values in column '{column}' to bounds [{round(lower_bound, 2)}, {round(upper_bound, 2)}]."
        elif action == "preview":
            affected = outlier_count
            msg = f"Identified {affected} outlier values in column '{column}'."
        else:
            raise ValueError(f"Unknown outlier action: '{action}'")

        if not preview_only and action != "preview":
            session.record_action(
                action_type=f"Outliers: {action} on {column}",
                details={"column": column, "method": method, "threshold": threshold, "affected": affected},
                previous_df=session.active_df
            )
            session.active_df = df

        return {
            "success": True,
            "action": f"outliers_{action}",
            "message": msg,
            "rows_before": rows_before,
            "rows_after": len(df),
            "cols_before": len(df.columns),
            "cols_after": len(df.columns),
            "affected_count": affected,
            "preview_rows": df_to_records(df, limit=10)
        }

    @staticmethod
    def clean_dtypes(
        dataset_id: str,
        column: str,
        target_dtype: str,
        date_format: Optional[str] = None,
        preview_only: bool = False
    ) -> Dict[str, Any]:
        session = dataset_service.get_session_or_404(dataset_id)
        df = session.active_df.copy()
        if column not in df.columns:
            raise ValueError(f"Column '{column}' not found.")
        
        try:
            if target_dtype in ["int", "integer"]:
                df[column] = pd.to_numeric(df[column], errors="coerce").fillna(0).astype(int)
            elif target_dtype in ["float"]:
                df[column] = pd.to_numeric(df[column], errors="coerce").astype(float)
            elif target_dtype in ["string", "str"]:
                df[column] = df[column].astype(str)
            elif target_dtype in ["boolean", "bool"]:
                df[column] = df[column].astype(bool)
            elif target_dtype in ["datetime"]:
                df[column] = pd.to_datetime(df[column], format=date_format, errors="coerce")
            else:
                raise ValueError(f"Unsupported target dtype: {target_dtype}")
        except Exception as e:
            raise ValueError(f"Failed to convert column '{column}' to {target_dtype}: {str(e)}")

        msg = f"Converted column '{column}' to {target_dtype}."

        if not preview_only:
            session.record_action(
                action_type=f"Convert Dtype: {column} -> {target_dtype}",
                details={"column": column, "target_dtype": target_dtype},
                previous_df=session.active_df
            )
            session.active_df = df

        return {
            "success": True,
            "action": "convert_dtype",
            "message": msg,
            "rows_before": len(df),
            "rows_after": len(df),
            "cols_before": len(df.columns),
            "cols_after": len(df.columns),
            "affected_count": len(df),
            "preview_rows": df_to_records(df, limit=10)
        }

    @staticmethod
    def clean_strings(
        dataset_id: str,
        columns: List[str],
        operation: str,
        target_str: Optional[str] = None,
        replacement_str: Optional[str] = None,
        preview_only: bool = False
    ) -> Dict[str, Any]:
        session = dataset_service.get_session_or_404(dataset_id)
        df = session.active_df.copy()
        target_cols = [c for c in columns if c in df.columns]

        for col in target_cols:
            s = df[col].astype(str)
            if operation == "trim":
                df[col] = s.str.strip()
            elif operation == "lowercase":
                df[col] = s.str.lower()
            elif operation == "uppercase":
                df[col] = s.str.upper()
            elif operation == "capitalize":
                df[col] = s.str.capitalize()
            elif operation == "replace" and target_str is not None:
                df[col] = s.str.replace(target_str, replacement_str or "", regex=False)

        msg = f"Applied string operation '{operation}' on {len(target_cols)} column(s)."

        if not preview_only:
            session.record_action(
                action_type=f"String Clean: {operation}",
                details={"columns": target_cols, "operation": operation},
                previous_df=session.active_df
            )
            session.active_df = df

        return {
            "success": True,
            "action": f"string_{operation}",
            "message": msg,
            "rows_before": len(df),
            "rows_after": len(df),
            "cols_before": len(df.columns),
            "cols_after": len(df.columns),
            "affected_count": len(df),
            "preview_rows": df_to_records(df, limit=10)
        }

    @staticmethod
    def clean_categories(
        dataset_id: str,
        column: str,
        operation: str,
        mapping: Optional[Dict[str, str]] = None,
        rare_threshold_percent: float = 2.0,
        other_label: str = "Other",
        preview_only: bool = False
    ) -> Dict[str, Any]:
        session = dataset_service.get_session_or_404(dataset_id)
        df = session.active_df.copy()
        if column not in df.columns:
            raise ValueError(f"Column '{column}' not found.")

        if operation in ["rename", "merge"] and mapping:
            df[column] = df[column].astype(str).replace(mapping)
            msg = f"Remapped categories in column '{column}'."
        elif operation == "group_rare":
            val_counts = df[column].value_counts(normalize=True) * 100
            rare_cats = val_counts[val_counts < rare_threshold_percent].index.tolist()
            df[column] = df[column].astype(str).apply(lambda x: other_label if x in rare_cats else x)
            msg = f"Grouped {len(rare_cats)} rare categories into '{other_label}' in column '{column}'."
        else:
            raise ValueError(f"Unknown categorical cleaning operation: '{operation}'")

        if not preview_only:
            session.record_action(
                action_type=f"Categorical Clean: {operation} on {column}",
                details={"column": column, "operation": operation},
                previous_df=session.active_df
            )
            session.active_df = df

        return {
            "success": True,
            "action": f"cat_{operation}",
            "message": msg,
            "rows_before": len(df),
            "rows_after": len(df),
            "cols_before": len(df.columns),
            "cols_after": len(df.columns),
            "affected_count": len(df),
            "preview_rows": df_to_records(df, limit=10)
        }

    @staticmethod
    def clean_columns(
        dataset_id: str,
        operation: str,
        rename_mapping: Optional[Dict[str, str]] = None,
        columns_to_drop: Optional[List[str]] = None,
        new_column_order: Optional[List[str]] = None,
        preview_only: bool = False
    ) -> Dict[str, Any]:
        session = dataset_service.get_session_or_404(dataset_id)
        df = session.active_df.copy()
        cols_before = len(df.columns)

        if operation == "rename" and rename_mapping:
            df = df.rename(columns=rename_mapping)
            msg = f"Renamed {len(rename_mapping)} column(s)."
        elif operation == "drop" and columns_to_drop:
            valid_drops = [c for c in columns_to_drop if c in df.columns]
            df = df.drop(columns=valid_drops)
            msg = f"Dropped {len(valid_drops)} column(s): {', '.join(valid_drops)}."
        elif operation == "reorder" and new_column_order:
            remaining = [c for c in df.columns if c not in new_column_order]
            valid_new = [c for c in new_column_order if c in df.columns] + remaining
            df = df[valid_new]
            msg = "Reordered dataset columns."
        else:
            raise ValueError(f"Invalid column management operation: '{operation}'")

        if not preview_only:
            session.record_action(
                action_type=f"Column Management: {operation}",
                details={"operation": operation},
                previous_df=session.active_df
            )
            session.active_df = df

        return {
            "success": True,
            "action": f"column_{operation}",
            "message": msg,
            "rows_before": len(df),
            "rows_after": len(df),
            "cols_before": cols_before,
            "cols_after": len(df.columns),
            "affected_count": len(df.columns),
            "preview_rows": df_to_records(df, limit=10)
        }

cleaning_service = CleaningService()
