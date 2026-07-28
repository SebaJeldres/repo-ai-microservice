from pydantic import BaseModel, Field
from typing import List, Optional

class InvoiceItem(BaseModel):
    name: str = Field(description="Nombre o descripción detallada del producto")
    sku_or_code: Optional[str] = Field(None, description="Código de barras, SKU o código interno del producto si está visible")
    quantity: int = Field(..., description="Cantidad de unidades compradas/ingresadas")
    unit_price: float = Field(..., description="Precio unitario neto o bruto del producto")
    total_price: float = Field(..., description="Precio total por la línea del producto (cantidad x precio unitario)")

class ExtractedInvoiceData(BaseModel):
    document_number: Optional[str] = Field(None, description="Número de folio, boleta o factura")
    supplier_name: Optional[str] = Field(None, description="Nombre de la empresa emuidora/proveedor")
    items: List[InvoiceItem] = Field(..., description="Lista de todos los productos extraídos del documento")