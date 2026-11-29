from typing import Optional
from fastapi import APIRouter, HTTPException, Query
from app.services.correlation_service import correlation_service

router = APIRouter(prefix="/datasets/{dataset_id}/correlation", tags=["correlation"])

@router.get("")
def get_correlations(
    dataset_id: str,
    method: str = Query("pearson", pattern="^(pearson|spearman)$"),
    columns: Optional[str] = None
):
    try:
        col_list = columns.split(",") if columns else None
        return correlation_service.calculate_correlations(
            dataset_id=dataset_id,
            method=method,
            columns=col_list
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
