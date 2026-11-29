from fastapi import APIRouter, HTTPException
from app.services.statistics_service import statistics_service

router = APIRouter(prefix="/datasets/{dataset_id}/statistics", tags=["statistics"])

@router.get("")
def get_statistics(dataset_id: str):
    try:
        return statistics_service.get_all_descriptive_stats(dataset_id)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
