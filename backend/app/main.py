from fastapi import FastAPI

from .api.routes import router
from .api.ws import ws_router

# Frontend jest serwowany z tej samej domeny (nginx / proxy Vite), wiec CORS nie jest potrzebny.
app = FastAPI(title="RPS Simulator AI")
app.include_router(router)
app.include_router(ws_router)


@app.get("/")
def root():
    return {"status": "ok", "project": "RPS Simulator AI"}
