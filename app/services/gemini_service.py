import os
import json
from google import genai
from google.genai import types
from app.schemas.invoice import ExtractedInvoiceData
from dotenv import load_dotenv

class GeminiInvoiceService:
    def __init__(self):
        # La API Key se obtiene del .env o variable de entorno
        api_key = os.getenv("GEMINI_API_KEY")
        self.client = genai.Client(api_key=api_key) if api_key else None

    async def analyze_invoice(self, file_bytes: bytes, mime_type: str) -> ExtractedInvoiceData:
        if not self.client:
            raise ValueError("GEMINI_API_KEY no está configurada en las variables de entorno.")

        prompt = """
        Analiza este documento (boleta o factura de compra) y extrae de forma precisa
        todos los productos o ítems detallados en el comprobante.
        Extrae la cantidad, precio unitario, precio total y nombre claro del producto.
        """

        # Llamada estructurada a Gemini 2.5 / 1.5 Flash
        response = self.client.models.generate_content(
            model='gemini-2.0-flash',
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

        # Retorna el objeto deserializado automáticamente
        return ExtractedInvoiceData.model_validate_json(response.text)