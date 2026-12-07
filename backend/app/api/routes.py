from fastapi import APIRouter

from ..sim.sessions import MAX_SESSIONS, active_sessions, registry

router = APIRouter(prefix="/api")


@router.get("/health")
def health():
    return {"status": "ok", "sessions": active_sessions(), "max_sessions": MAX_SESSIONS}


@router.get("/models")
def list_models():
    runs = registry.runs()
    return {
        "models": [{"name": r["name"], "file": r["file"], "env": r["env"], "results": r["results"]}
                   for r in runs],
        "default_model": runs[0]["name"] if runs else None,
    }
