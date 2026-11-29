from typing import List, Dict, Any, Optional
from pydantic import BaseModel

class GenerateReportRequest(BaseModel):
    report_type: str  # 'eda', 'hypothesis', 'ml', 'full'
    include_ai: bool = True
    title: Optional[str] = None
    test_id: Optional[str] = None
    model_id: Optional[str] = None

class ReportContentResponse(BaseModel):
    title: str
    report_type: str
    generated_at: str
    dataset_name: str
    sections: List[Dict[str, Any]]
