from fastapi import FastAPI

app = FastAPI(title="Warehouse AI Microservice")

@app.get("/")
def read_root():
    return {"status": "online", "service": "Warehouse AI Core"}
