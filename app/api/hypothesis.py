from typing import Dict, Any
from fastapi import APIRouter, HTTPException
from app.services.hypothesis_service import hypothesis_service
from app.schemas.hypothesis import RunTestRequest, MultipleTestingRequest

router = APIRouter(prefix="/datasets/{dataset_id}/hypothesis", tags=["hypothesis"])

@router.get("/suggestions")
def get_hypothesis_suggestions(dataset_id: str):
    try:
        return hypothesis_service.generate_suggestions(dataset_id)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.post("/recommend-test")
def recommend_statistical_test(dataset_id: str, variables: Dict[str, Any]):
    try:
        return hypothesis_service.recommend_test(dataset_id, variables)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.post("/run")
def run_hypothesis_test(dataset_id: str, req: RunTestRequest):
    try:
        return hypothesis_service.run_test(
            dataset_id=dataset_id,
            test_type=req.test_type,
            research_question=req.research_question,
            h0=req.h0,
            h1=req.h1,
            variables=req.variables,
            alpha=req.alpha,
            alternative=req.alternative
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.post("/multiple-testing")
def adjust_multiple_testing(dataset_id: str, req: MultipleTestingRequest):
    try:
        return hypothesis_service.adjust_multiple_testing(
            p_values=req.p_values,
            test_names=req.test_names,
            method=req.method,
            alpha=req.alpha
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
