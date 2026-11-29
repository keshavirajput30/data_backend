from typing import Optional, List
from fastapi import APIRouter, HTTPException, Query
from app.services.model_selection_service import model_selection_service
from app.services.ml_training_service import ml_training_service
from app.schemas.machine_learning import TrainModelRequest, ModelComparisonRequest

router = APIRouter(prefix="/datasets/{dataset_id}/ml", tags=["machine_learning"])

@router.get("/recommend-problem")
def recommend_ml_problem(dataset_id: str, target: Optional[str] = None):
    try:
        return model_selection_service.recommend_problem(dataset_id, target)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.get("/model-options")
def get_model_options(problem_type: str = Query("classification")):
    try:
        return model_selection_service.get_model_options(problem_type)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.post("/train")
def train_model(dataset_id: str, req: TrainModelRequest):
    try:
        return ml_training_service.train_and_evaluate(dataset_id, req.model_dump())
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.post("/compare")
def compare_models(dataset_id: str, req: ModelComparisonRequest):
    try:
        return ml_training_service.compare_models(dataset_id, req.model_ids, req.ranking_metric)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
