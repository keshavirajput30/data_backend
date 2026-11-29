import io
from typing import Optional
from fastapi import APIRouter, HTTPException, Response
from app.services.dataset_service import dataset_service
from app.services.report_service import report_service

router = APIRouter(prefix="/datasets/{dataset_id}/export", tags=["export"])

@router.get("/csv")
def export_dataset_csv(dataset_id: str):
    session = dataset_service.get_session_or_404(dataset_id)
    csv_bytes = session.active_df.to_csv(index=False).encode("utf-8")
    return Response(
        content=csv_bytes,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{session.name}_cleaned.csv"'}
    )

@router.get("/excel")
def export_dataset_excel(dataset_id: str):
    session = dataset_service.get_session_or_404(dataset_id)
    buffer = io.BytesIO()
    session.active_df.to_excel(buffer, index=False, engine="openpyxl")
    buffer.seek(0)
    return Response(
        content=buffer.getvalue(),
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="{session.name}_cleaned.xlsx"'}
    )

@router.get("/eda-report")
def export_eda_report_pdf(dataset_id: str, title: Optional[str] = None):
    try:
        pdf_bytes = report_service.generate_eda_pdf(dataset_id, title)
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="EDA_Report_{dataset_id[:8]}.pdf"'}
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.get("/hypothesis-report")
def export_hypothesis_report_pdf(dataset_id: str, test_id: str):
    try:
        pdf_bytes = report_service.generate_hypothesis_pdf(dataset_id, test_id)
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="Hypothesis_Report_{test_id[:8]}.pdf"'}
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.get("/ml-report")
def export_ml_report_pdf(dataset_id: str, model_id: str):
    try:
        pdf_bytes = report_service.generate_ml_pdf(dataset_id, model_id)
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="ML_Report_{model_id[:8]}.pdf"'}
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
