from fastapi import APIRouter, HTTPException
from app.services.profiling_service import profiling_service

router = APIRouter(prefix="/datasets/{dataset_id}/profile", tags=["profiling"])

@router.get("")
def get_full_profile(dataset_id: str):
    try:
        return profiling_service.get_full_profile(dataset_id)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.get("/column/{column_name}")
def get_column_profile(dataset_id: str, column_name: str):
    try:
        return profiling_service.get_column_profile(dataset_id, column_name)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
