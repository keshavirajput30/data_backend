from typing import List, Dict, Any, Optional
from pydantic import BaseModel

class CleaningOperationHistoryItem(BaseModel):
    action_id: str
    action_type: str
    timestamp: float
    details: Dict[str, Any]

class MissingValuesCleanRequest(BaseModel):
    action: str  # 'drop_rows', 'drop_columns', 'impute'
    columns: Optional[List[str]] = None
    strategy: Optional[str] = None  # 'mean', 'median', 'mode', 'constant', 'ffill', 'bfill'
    fill_value: Optional[Any] = None

class DuplicatesCleanRequest(BaseModel):
    columns: Optional[List[str]] = None
    keep: Optional[str] = "first"  # 'first', 'last', False

class OutlierCleanRequest(BaseModel):
    column: str
    method: str = "iqr"  # 'iqr', 'zscore'
    threshold: float = 1.5  # 1.5 for IQR, 3.0 for z-score
    action: str = "remove"  # 'remove', 'cap', 'preview'

class DtypeConvertRequest(BaseModel):
    column: str
    target_dtype: str  # 'int', 'float', 'string', 'boolean', 'datetime'
    date_format: Optional[str] = None

class StringCleanRequest(BaseModel):
    columns: List[str]
    operation: str  # 'trim', 'lowercase', 'uppercase', 'capitalize', 'replace'
    target_str: Optional[str] = None
    replacement_str: Optional[str] = None

class CategoricalCleanRequest(BaseModel):
    column: str
    operation: str  # 'rename', 'merge', 'group_rare'
    mapping: Optional[Dict[str, str]] = None
    rare_threshold_percent: Optional[float] = 2.0
    other_label: Optional[str] = "Other"

class ColumnManagementRequest(BaseModel):
    operation: str  # 'rename', 'drop', 'reorder'
    rename_mapping: Optional[Dict[str, str]] = None
    columns_to_drop: Optional[List[str]] = None
    new_column_order: Optional[List[str]] = None

class CleaningResultResponse(BaseModel):
    success: bool
    action: str
    message: str
    rows_before: int
    rows_after: int
    cols_before: int
    cols_after: int
    affected_count: int
    preview_rows: List[Dict[str, Any]]
