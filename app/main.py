import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.invoice import router as invoice_router

app = FastAPI(
        title="Warehouse AI Microservice",
        description="Microservicio de lectura inteligente de facturas y RAG para bodega",
        version="1.0.0"
    )

ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "http://localhost:8000").split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(invoice_router)

@app.get("/")
def read_root():
    return {"status": "online", "service": "Warehouse AI Core"}
