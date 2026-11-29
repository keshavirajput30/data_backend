from fastapi import APIRouter, HTTPException, Query
from app.services.cleaning_service import cleaning_service
from app.schemas.cleaning import (
    MissingValuesCleanRequest, DuplicatesCleanRequest, OutlierCleanRequest,
    DtypeConvertRequest, StringCleanRequest, CategoricalCleanRequest, ColumnManagementRequest
)

router = APIRouter(prefix="/datasets/{dataset_id}/clean", tags=["cleaning"])

@router.get("/history")
def get_cleaning_history(dataset_id: str):
    try:
        return cleaning_service.get_history(dataset_id)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.post("/undo")
def undo_cleaning(dataset_id: str):
    try:
        return cleaning_service.undo(dataset_id)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.post("/reset")
def reset_cleaning(dataset_id: str):
    try:
        return cleaning_service.reset(dataset_id)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.post("/missing-values")
def clean_missing_values(dataset_id: str, req: MissingValuesCleanRequest, preview_only: bool = Query(False)):
    try:
        return cleaning_service.clean_missing_values(
            dataset_id=dataset_id,
            action=req.action,
            columns=req.columns,
            strategy=req.strategy,
            fill_value=req.fill_value,
            preview_only=preview_only
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.post("/duplicates")
def clean_duplicates(dataset_id: str, req: DuplicatesCleanRequest, preview_only: bool = Query(False)):
    try:
        return cleaning_service.clean_duplicates(
            dataset_id=dataset_id,
            columns=req.columns,
            keep=req.keep or "first",
            preview_only=preview_only
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.post("/outliers")
def clean_outliers(dataset_id: str, req: OutlierCleanRequest, preview_only: bool = Query(False)):
    try:
        return cleaning_service.clean_outliers(
            dataset_id=dataset_id,
            column=req.column,
            method=req.method,
            threshold=req.threshold,
            action=req.action,
            preview_only=preview_only
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.post("/dtypes")
def clean_dtypes(dataset_id: str, req: DtypeConvertRequest, preview_only: bool = Query(False)):
    try:
        return cleaning_service.clean_dtypes(
            dataset_id=dataset_id,
            column=req.column,
            target_dtype=req.target_dtype,
            date_format=req.date_format,
            preview_only=preview_only
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.post("/strings")
def clean_strings(dataset_id: str, req: StringCleanRequest, preview_only: bool = Query(False)):
    try:
        return cleaning_service.clean_strings(
            dataset_id=dataset_id,
            columns=req.columns,
            operation=req.operation,
            target_str=req.target_str,
            replacement_str=req.replacement_str,
            preview_only=preview_only
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.post("/categories")
def clean_categories(dataset_id: str, req: CategoricalCleanRequest, preview_only: bool = Query(False)):
    try:
        return cleaning_service.clean_categories(
            dataset_id=dataset_id,
            column=req.column,
            operation=req.operation,
            mapping=req.mapping,
            rare_threshold_percent=req.rare_threshold_percent or 2.0,
            other_label=req.other_label or "Other",
            preview_only=preview_only
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.post("/columns")
def clean_columns(dataset_id: str, req: ColumnManagementRequest, preview_only: bool = Query(False)):
    try:
        return cleaning_service.clean_columns(
            dataset_id=dataset_id,
            operation=req.operation,
            rename_mapping=req.rename_mapping,
            columns_to_drop=req.columns_to_drop,
            new_column_order=req.new_column_order,
            preview_only=preview_only
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
