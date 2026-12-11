from fastapi import FastAPI

from .api.routes import router
from .api.ws import ws_router

# The frontend is served from the same origin (nginx / Vite proxy), so CORS is not needed.
app = FastAPI(title="RPS Simulator AI")
app.include_router(router)
app.include_router(ws_router)


@app.get("/")
def root():
    return {"status": "ok", "project": "RPS Simulator AI"}
