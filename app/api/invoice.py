from fastapi import APIRouter, UploadFile, File, HTTPException, status
from app.services.gemini_service import GeminiInvoiceService
from app.schemas.invoice import ExtractedInvoiceData

router = APIRouter(prefix="/api/v1/invoice", tags=["Invoice Extraction"])
invoice_service = GeminiInvoiceService()

@router.post("/process", response_model=ExtractedInvoiceData)
async def process_invoice(file: UploadFile = File(...)):
    # Validar tipos de archivo permitidos
    allowed_types = ["application/pdf", "image/jpeg", "image/png", "image/webp"]
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Formato no soportado. Sube una imagen (JPG, PNG, WEBP) o un documento PDF."
        )

    try:
        contents = await file.read()
        extracted_data = await invoice_service.analyze_invoice(
            file_bytes=contents,
            mime_type=file.content_type
        )
        return extracted_data
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error procesando el documento con IA: {str(e)}"
        )