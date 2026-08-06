import os
from typing import Dict, Any
from fastapi import APIRouter, UploadFile, File, HTTPException, status
from pydantic import BaseModel
import chromadb
from google import genai

from app.services.gemini_service import GeminiInvoiceService
from app.schemas.invoice import ExtractedInvoiceData

router = APIRouter(prefix="/api/v1/invoice", tags=["Invoice Extraction & Vectorization"])
invoice_service = GeminiInvoiceService()

# -------------------------------------------------------------------
# Inicialización de Clientes para Vectorización
# -------------------------------------------------------------------
api_key = os.getenv("GEMINI_API_KEY")

# Inicializamos el cliente oficial de google-genai
genai_client = genai.Client(api_key=api_key) if api_key else genai.Client()

chroma_client = chromadb.PersistentClient(path="/app/chroma_db")
collection = chroma_client.get_or_create_collection(name="invoices_collection")


class VectorizeRequest(BaseModel):
    invoice_id: int
    document_text: str
    metadata: Dict[str, Any]


# -------------------------------------------------------------------
# Endpoints
# -------------------------------------------------------------------

@router.post("/process", response_model=ExtractedInvoiceData)
async def process_invoice(file: UploadFile = File(...)):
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


@router.post("/vectorize")
async def vectorize_invoice(request: VectorizeRequest):
    try:
        embedding_vector = None
        
        # Probamos con el modelo exacto que confirmó tu API Key
        for model_name in ["models/gemini-embedding-001", "models/gemini-embedding-2-preview"]:
            try:
                response = genai_client.models.embed_content(
                    model=model_name,
                    contents=request.document_text,
                )
                
                if hasattr(response, "embeddings") and response.embeddings:
                    embedding_vector = response.embeddings[0].values
                    break
                elif hasattr(response, "embedding") and response.embedding:
                    embedding_vector = response.embedding.values
                    break
            except Exception as embed_err:
                print(f"Intento con {model_name} falló: {embed_err}")
                continue

        if not embedding_vector:
            raise ValueError("No se pudo obtener el vector de embeddings con los modelos disponibles.")

        doc_id = f"invoice_{request.invoice_id}"

        # Guardar en ChromaDB
        collection.upsert(
            documents=[request.document_text],
            embeddings=[embedding_vector],
            metadatas=[request.metadata],
            ids=[doc_id]
        )

        return {
            "status": "success",
            "message": "Boleta vectorizada exitosamente",
            "vector_id": doc_id
        }

    except Exception as e:
        print(f"Error detallado en vectorize_invoice: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error en la vectorización: {str(e)}"
        )

@router.get("/invoices")
def get_all_vectorized_invoices():
    try:
        client = chromadb.PersistentClient(path='/app/chroma_db')
        collection = client.get_collection(name='invoices_collection')
        
        # Pedimos explícitamente incluir metadatas y documents
        results = collection.get(include=["metadatas", "documents"])
        
        items = []
        ids = results.get("ids", [])
        metadatas = results.get("metadatas", [])
        documents = results.get("documents", [])
        
        for i in range(len(ids)):
            items.append({
                "id": ids[i],
                "metadata": metadatas[i] if i < len(metadatas) and metadatas[i] else {},
                "document": documents[i] if i < len(documents) and documents[i] else ""
            })
        
        return {
            "total": len(items),
            "data": items
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error al consultar ChromaDB: {str(e)}")