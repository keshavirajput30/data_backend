from typing import List, Dict, Any, Optional
from pydantic import BaseModel

class DatasetColumnInfo(BaseModel):
    name: str
    dtype: str
    classified_type: str
    non_null_count: int
    missing_count: int
    missing_percentage: float
    unique_count: int
    unique_percentage: float
    sample_values: List[Any] = []

class DatasetOverview(BaseModel):
    dataset_id: str
    name: str
    file_format: str
    row_count: int
    column_count: int
    numerical_columns_count: int
    categorical_columns_count: int
    datetime_columns_count: int
    boolean_columns_count: int
    missing_cells_count: int
    missing_cells_percentage: float
    duplicate_rows_count: int
    duplicate_rows_percentage: float
    memory_usage_bytes: int
    memory_usage_human: str
    created_at: float
    columns: List[DatasetColumnInfo]

class ImportPreviewRequest(BaseModel):
    filename: str
    delimiter: Optional[str] = None
    encoding: Optional[str] = "utf-8"
    header_row: Optional[int] = 0
    skip_rows: Optional[int] = 0
    decimal: Optional[str] = "."
    sheet_name: Optional[str] = None
    flatten_nested: Optional[bool] = True

class ImportPreviewResponse(BaseModel):
    filename: str
    file_format: str
    total_rows: int
    total_columns: int
    detected_columns: List[Dict[str, str]]
    preview_rows: List[Dict[str, Any]]
    sheets: Optional[List[str]] = None

class SampleDatasetInfo(BaseModel):
    id: str
    name: str
    filename: str
    description: str
    category: str
    rows: int
    cols: int
