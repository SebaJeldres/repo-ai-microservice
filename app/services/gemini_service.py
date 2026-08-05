import os
from google import genai
from google.genai import types
from fastapi import HTTPException, status
from app.schemas.invoice import ExtractedInvoiceData

class GeminiInvoiceService:
    def __init__(self):
        self.api_key = os.getenv("GEMINI_API_KEY")

    async def analyze_invoice(self, file_bytes: bytes, mime_type: str) -> ExtractedInvoiceData:
        if not self.api_key:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="GEMINI_API_KEY no está configurada en las variables de entorno."
            )

        # PROMPT COMPLETO: Cabecera + Items
        prompt = """
        Analiza detenidamente esta factura o comprobante de compra y extrae:
        1. invoice_number: Número o folio del comprobante (ejemplo: "FAC-202608-002").
        2. supplier_name: Nombre o razón social de la empresa emisora/proveedor.
        3. issue_date: Fecha de emisión en formato YYYY-MM-DD (ejemplo: "2026-08-03").
        4. total_amount: Monto total final a pagar (número entero o decimal).
        5. items: Lista de productos comprados. Para cada producto extrae:
           - code / sku_or_code: Código o SKU si existe.
           - name: Nombre o descripción del producto.
           - quantity: Cantidad (número entero).
           - unit_price: Precio unitario.
           - total_price: Precio total del ítem.
        """

        try:
            client = genai.Client(api_key=self.api_key)

            response = client.models.generate_content(
                model='models/gemini-3.6-flash', 
                contents=[
                    types.Part.from_bytes(
                        data=file_bytes,
                        mime_type=mime_type,
                    ),
                    prompt
                ],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=ExtractedInvoiceData,
                    temperature=0.1
                ),
            )

            return ExtractedInvoiceData.model_validate_json(response.text)

        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Error en el procesamiento del comprobante con la IA: {str(e)}"
            )