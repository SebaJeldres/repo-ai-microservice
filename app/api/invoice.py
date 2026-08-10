import os
from typing import Dict, Any
from fastapi import APIRouter, UploadFile, File, HTTPException, status
from pydantic import BaseModel
import chromadb
from google import genai
from google.genai import types

from app.services.gemini_service import GeminiInvoiceService
from app.schemas.invoice import ExtractedInvoiceData

router = APIRouter(prefix="/api/v1/invoice", tags=["Invoice Extraction & Vectorization"])
invoice_service = GeminiInvoiceService()

# -------------------------------------------------------------------
# Inicialización de Clientes para Vectorización
# -------------------------------------------------------------------
api_key = os.getenv("GEMINI_API_KEY")
genai_client = genai.Client(api_key=api_key) if api_key else genai.Client()

chroma_client = chromadb.PersistentClient(path="/app/chroma_db")
collection = chroma_client.get_or_create_collection(name="invoices_collection")


class VectorizeRequest(BaseModel):
    invoice_id: int
    document_text: str
    metadata: Dict[str, Any]


class QueryRequest(BaseModel):
    question: str


# -------------------------------------------------------------------
# Helper: Función para generar Embeddings de forma consistente
# -------------------------------------------------------------------
def get_embedding(text: str) -> list:
    for model_name in ["models/gemini-embedding-001", "models/gemini-embedding-2-preview"]:
        try:
            response = genai_client.models.embed_content(
                model=model_name,
                contents=text,
            )
            if hasattr(response, "embeddings") and response.embeddings:
                return response.embeddings[0].values
            elif hasattr(response, "embedding") and response.embedding:
                return response.embedding.values
        except Exception as embed_err:
            print(f"Intento con {model_name} falló: {embed_err}")
            continue
    raise ValueError("No se pudo obtener el vector de embeddings.")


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
        embedding_vector = get_embedding(request.document_text)
        doc_id = f"invoice_{request.invoice_id}"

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


@router.post("/rag/query")
async def rag_query(payload: QueryRequest):
    question = payload.question.strip()
    
    if not question:
        raise HTTPException(status_code=400, detail="La pregunta no puede estar vacía.")

    try:
        # Detectar si la pregunta busca orden cronológico o listado global
        temporal_keywords = ["última", "ultima", "más reciente", "mas reciente", "primera", "historial", "todas", "resumen"]
        is_temporal_query = any(kw in question.lower() for kw in temporal_keywords)

        if is_temporal_query:
            # Para consultas temporales o globales, recuperamos más contexto para poder comparar fechas
            all_data = collection.get(include=["documents", "metadatas"])
            documents = all_data.get("documents", [])
            metadatas = all_data.get("metadatas", [])
            distances = [0.0] * len(documents)  # Distancia ficticia
        else:
            # Búsqueda vectorial tradicional por similitud
            query_vector = get_embedding(question)
            results = collection.query(
                query_embeddings=[query_vector],
                n_results=5
            )
            documents = results.get("documents", [[]])[0]
            distances = results.get("distances", [[]])[0]
            metadatas = results.get("metadatas", [[]])[0]

        # Umbral Anti-Alucinación (solo aplica para búsquedas vectoriales)
        MAX_DISTANCE_THRESHOLD = 1.25 
        valid_contexts = []
        sources = []

        for doc, dist, meta in zip(documents, distances, metadatas):
            if is_temporal_query or dist <= MAX_DISTANCE_THRESHOLD:
                valid_contexts.append(doc)
                sources.append({
                    "invoice_number": meta.get("invoice_number", "N/A") if meta else "N/A",
                    "supplier_name": meta.get("supplier_name", "Desconocido") if meta else "Desconocido",
                    "distance": round(dist, 4)
                })

        if not valid_contexts:
            return {
                "answer": "No encontré información relevante en los documentos y facturas registrados para responder a tu consulta.",
                "sources": [],
                "found_context": False
            }

        # Prompt Estricto
        context_text = "\n\n---\n\n".join(valid_contexts)

        system_instruction = """
            Eres un Asistente de Auditoría e Inventario experto y riguroso.
            Tu regla fundamental es responder ÚNICAMENTE utilizando la información provista en la sección CONTEXTO.

            EQUIVALENCIAS TERMINOLÓGICAS:
            - Precio = Valor Total = Monto Total = Costo = Dinero.
            - Proveedor = Empresa Emisora = Vendedor = Marca.
            - Cliente = Empresa Receptora = Comprador.

            REGLAS ESTRUCTURALES Y TEMPORALES:
            1. Analiza el contexto entendiendo las equivalencias terminológicas anteriores.
            2. Para preguntas temporales ("última", "más reciente"), compara las fechas correspondientes (Emisión vs Registro).
            3. Si la respuesta NO se encuentra en el CONTEXTO, responde strictly: "No dispongo de esa información en las facturas y documentos registrados."

            INSTRUCCIONES DE FORMATO OBLIGATORIAS:
            1. Si la consulta involucra listar, comparar o resumir 2 o más facturas o productos, DEBES responder SIEMPRE utilizando una TABLA MARKDOWN.
            2. Utiliza exactamente este formato de tabla:

            | N° Factura | Fecha Emisión | Proveedor | Total |
            | --- | --- | --- | --- |
            | FAC-202608-002 | 2026-08-03 | DISTRIBUIDORA DE ALIMENTOS | $86,870.00 |

            3. No uses listas con asteriscos (*) ni encabezados (###) para desglosar facturas si se pueden resumir en una tabla.
            """

            

        user_prompt = f"""
        CONTEXTO EXTRAÍDO DE LA BASE DE DATOS VECTORIAL:
        {context_text}

        PREGUNTA DEL USUARIO:
        {question}
        """

        response = genai_client.models.generate_content(
            model="gemini-3.6-flash",
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.1
            )
        )

        answer_text = response.text or ""

        # Limpiar fuentes si la respuesta indica que no encontró información
        is_negative = "no dispongo de esa información" in answer_text.lower() or "no encontré información" in answer_text.lower()
        final_sources = [] if is_negative else sources

        return {
            "answer": answer_text,
            "sources": final_sources,
            "found_context": not is_negative
        }

    except Exception as e:
        print(f"Error en RAG Query: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error procesando la consulta: {str(e)}")