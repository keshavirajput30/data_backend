from typing import List, Dict, Any, Optional
from pydantic import BaseModel

class NumericalColumnStats(BaseModel):
    column: str
    count: int
    missing: int
    mean: Optional[float] = None
    median: Optional[float] = None
    mode: Optional[float] = None
    std: Optional[float] = None
    variance: Optional[float] = None
    min: Optional[float] = None
    max: Optional[float] = None
    range: Optional[float] = None
    q1: Optional[float] = None
    q2: Optional[float] = None
    q3: Optional[float] = None
    iqr: Optional[float] = None
    skewness: Optional[float] = None
    kurtosis: Optional[float] = None
    cv: Optional[float] = None
    histogram_bins: List[Dict[str, Any]] = []

class CategoricalColumnStats(BaseModel):
    column: str
    count: int
    missing: int
    unique_count: int
    mode: Optional[Any] = None
    frequencies: List[Dict[str, Any]] = []

class ChartConfigRequest(BaseModel):
    chart_type: str  # 'bar', 'grouped_bar', 'stacked_bar', 'line', 'area', 'histogram', 'scatter', 'bubble', 'pie', 'donut', 'box', 'violin', 'heatmap', 'density'
    x_column: Optional[str] = None
    y_column: Optional[str] = None
    group_column: Optional[str] = None
    color_column: Optional[str] = None
    size_column: Optional[str] = None
    aggregation: Optional[str] = "count"  # 'count', 'sum', 'mean', 'median', 'min', 'max'
    bins: Optional[int] = 20
    title: Optional[str] = None
    filter_column: Optional[str] = None
    filter_values: Optional[List[Any]] = None

class ChartDataResponse(BaseModel):
    chart_type: str
    title: str
    data: List[Dict[str, Any]]
    meta: Dict[str, Any] = {}

class CorrelationResponse(BaseModel):
    method: str  # 'pearson' or 'spearman'
    columns: List[str]
    matrix: List[List[Optional[float]]]
    p_value_matrix: List[List[Optional[float]]]
    strong_positive: List[Dict[str, Any]]
    strong_negative: List[Dict[str, Any]]
    moderate: List[Dict[str, Any]]
