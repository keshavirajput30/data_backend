import json
from typing import Optional, List
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, Query
from app.services.import_service import import_service
from app.services.dataset_service import dataset_service
from app.services.profiling_service import profiling_service

router = APIRouter(prefix="/datasets", tags=["datasets"])

@router.get("/samples")
def get_sample_datasets():
    return import_service.get_sample_datasets()

@router.post("/samples/{sample_id}/load")
def load_sample_dataset(sample_id: str):
    try:
        session = import_service.load_sample_dataset(sample_id)
        overview = dataset_service.get_overview(session.dataset_id)
        return {"success": True, "dataset_id": session.dataset_id, "overview": overview}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.post("/import/preview")
async def preview_upload(
    file: UploadFile = File(...),
    options: Optional[str] = Form(None)
):
    try:
        file_bytes = await file.read()
        opts = json.loads(options) if options else {}
        preview_data = import_service.preview_uploaded_file(file_bytes, file.filename, opts)
        return preview_data
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.post("/upload")
async def upload_dataset(
    file: UploadFile = File(...),
    name: Optional[str] = Form(None),
    options: Optional[str] = Form(None)
):
    try:
        file_bytes = await file.read()
        opts = json.loads(options) if options else {}
        session = import_service.import_dataset(file_bytes, file.filename, name=name, options=opts)
        overview = dataset_service.get_overview(session.dataset_id)
        return {"success": True, "dataset_id": session.dataset_id, "overview": overview}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.get("/{dataset_id}/overview")
def get_dataset_overview(dataset_id: str):
    try:
        return dataset_service.get_overview(dataset_id)
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))

@router.get("/{dataset_id}/preview")
def get_dataset_preview(
    dataset_id: str,
    page: int = Query(1, ge=1),
    page_size: int = Query(25, ge=5, le=200),
    sort_column: Optional[str] = None,
    sort_direction: str = Query("asc", pattern="^(asc|desc)$"),
    columns: Optional[str] = None,
    search: Optional[str] = None
):
    try:
        cols_list = columns.split(",") if columns else None
        return dataset_service.get_preview(
            dataset_id=dataset_id,
            page=page,
            page_size=page_size,
            sort_column=sort_column,
            sort_direction=sort_direction,
            columns=cols_list,
            search_query=search
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.get("/{dataset_id}/quality")
def get_data_quality(dataset_id: str):
    try:
        return profiling_service.get_data_quality(dataset_id)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
