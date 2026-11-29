from typing import List, Dict, Any, Optional
from pydantic import BaseModel

class AIInterpretationRequest(BaseModel):
    context_type: str  # 'dataset_summary', 'quality', 'statistics', 'chart', 'correlation', 'hypothesis', 'ml'
    metadata: Dict[str, Any]
    user_query: Optional[str] = None

class AIInterpretationResponse(BaseModel):
    summary: str
    insights: List[str]
    practical_implications: str
    limitations: str
    recommended_next_steps: List[str]
    is_gemini_powered: bool
