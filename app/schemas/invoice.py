from pydantic import BaseModel, Field
from typing import List, Optional

class InvoiceItem(BaseModel):
    name: str = Field(description="Nombre o descripción detallada del producto")
    sku_or_code: Optional[str] = Field(None, description="Código de barras, SKU o código interno del producto si está visible")
    quantity: int = Field(..., description="Cantidad de unidades compradas/ingresadas")
    unit_price: float = Field(..., description="Precio unitario neto o bruto del producto")
    total_price: float = Field(..., description="Precio total por la línea del producto (cantidad x precio unitario)")

class ExtractedInvoiceData(BaseModel):
    invoice_number: Optional[str] = Field(None, description="Número de folio, boleta o factura (ejemplo: FAC-202608-002)")
    supplier_name: Optional[str] = Field(None, description="Nombre de la empresa emisora/proveedor")
    issue_date: Optional[str] = Field(None, description="Fecha de emisión del documento en formato YYYY-MM-DD")
    total_amount: Optional[float] = Field(None, description="Monto total final a pagar en la factura")
    items: List[InvoiceItem] = Field(..., description="Lista de todos los productos extraídos del documento")