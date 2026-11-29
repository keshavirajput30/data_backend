from fastapi import APIRouter, HTTPException
from app.services.gemini_service import gemini_service
from app.schemas.ai import AIInterpretationRequest

router = APIRouter(prefix="/datasets/{dataset_id}/ai", tags=["ai"])

@router.get("/status")
def get_ai_status():
    return {
        "is_configured": gemini_service.is_configured(),
        "model": gemini_service.model_name
    }

@router.post("/interpret")
def interpret_context(dataset_id: str, req: AIInterpretationRequest):
    try:
        ctx = req.context_type
        meta = req.metadata
        if ctx == "dataset_summary":
            return gemini_service.interpret_dataset_summary(meta)
        elif ctx == "hypothesis":
            return gemini_service.interpret_hypothesis_result(meta)
        elif ctx == "ml":
            return gemini_service.interpret_ml_evaluation(meta)
        else:
            return gemini_service.interpret_dataset_summary(meta)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
