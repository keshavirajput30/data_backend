import os
from pathlib import Path
from typing import Dict, Any, List, Optional
import pandas as pd
from app.config import settings
from app.utils.file_validation import parse_file_to_df, get_excel_sheets
from app.utils.session_manager import session_manager, DatasetSession
from app.utils.data_types import classify_column, sanitize_dict, df_to_records

class ImportService:
    @staticmethod
    def get_sample_datasets() -> List[Dict[str, Any]]:
        samples = [
            {
                "id": "sales_performance",
                "name": "Sales & Retail Transactions",
                "filename": "sales_performance.csv",
                "description": "500 retail orders across 5 categories, customer demographics, discounts, satisfaction ratings, and returns.",
                "category": "Retail & E-commerce",
                "rows": 500,
                "cols": 11
            },
            {
                "id": "customer_churn",
                "name": "Telecom Customer Churn",
                "filename": "customer_churn.csv",
                "description": "600 subscriber accounts with contract types, tenure, monthly & total charges, tech support, and churn outcomes.",
                "category": "Customer Analytics",
                "rows": 600,
                "cols": 11
            },
            {
                "id": "student_performance",
                "name": "Student Academic Performance",
                "filename": "student_performance.csv",
                "description": "450 students with study hours, parental education, test prep status, exam scores across Math/Reading/Writing, and pass/fail.",
                "category": "Education",
                "rows": 450,
                "cols": 11
            },
            {
                "id": "employee_attrition",
                "name": "HR Employee Attrition",
                "filename": "employee_attrition.csv",
                "description": "400 staff members covering salary, department, job satisfaction, work-life balance, overtime, and turnover.",
                "category": "Human Resources",
                "rows": 400,
                "cols": 10
            },
            {
                "id": "marketing_campaign",
                "name": "Digital Marketing Campaign ROI",
                "filename": "marketing_campaign.csv",
                "description": "350 campaigns across Google Ads, Facebook, Email, etc. tracking impressions, CTR, conversions, CPA, and ROI.",
                "category": "Marketing & Advertising",
                "rows": 350,
                "cols": 10
            }
        ]
        return samples

    @staticmethod
    def load_sample_dataset(sample_id: str) -> DatasetSession:
        samples = {s["id"]: s for s in ImportService.get_sample_datasets()}
        if sample_id not in samples:
            raise ValueError(f"Sample dataset '{sample_id}' not found.")
        
        sample_meta = samples[sample_id]
        file_path = settings.SAMPLES_DIR / sample_meta["filename"]
        if not file_path.exists():
            raise FileNotFoundError(f"Sample file {sample_meta['filename']} does not exist on disk.")
        
        df = pd.read_csv(file_path)
        session = session_manager.create_session(
            name=sample_meta["name"],
            file_format="csv",
            df=df
        )
        return session

    @staticmethod
    def preview_uploaded_file(
        file_bytes: bytes,
        filename: str,
        options: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        options = options or {}
        sheets = None
        ext = "." + filename.split(".")[-1].lower() if "." in filename else ""
        if ext in [".xlsx", ".xls"]:
            sheets = get_excel_sheets(file_bytes)
        
        df, file_format = parse_file_to_df(file_bytes, filename, options)
        
        detected_columns = [
            {"name": col, "dtype": str(df[col].dtype), "type": classify_column(df[col])}
            for col in df.columns
        ]
        
        preview_rows = df_to_records(df, limit=20)
        
        return {
            "filename": filename,
            "file_format": file_format,
            "total_rows": len(df),
            "total_columns": len(df.columns),
            "detected_columns": detected_columns,
            "preview_rows": preview_rows,
            "sheets": sheets
        }

    @staticmethod
    def import_dataset(
        file_bytes: bytes,
        filename: str,
        name: Optional[str] = None,
        options: Optional[Dict[str, Any]] = None
    ) -> DatasetSession:
        df, file_format = parse_file_to_df(file_bytes, filename, options)
        dataset_name = name or Path(filename).stem.replace("_", " ").title()
        session = session_manager.create_session(
            name=dataset_name,
            file_format=file_format,
            df=df
        )
        return session

import_service = ImportService()
