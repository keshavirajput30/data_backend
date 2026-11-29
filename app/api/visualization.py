from fastapi import APIRouter, HTTPException
from app.services.visualization_service import visualization_service
from app.schemas.statistics import ChartConfigRequest

router = APIRouter(prefix="/datasets/{dataset_id}/charts", tags=["visualization"])

@router.post("")
def generate_chart(dataset_id: str, config: ChartConfigRequest):
    try:
        return visualization_service.generate_chart_data(dataset_id, config.model_dump())
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
