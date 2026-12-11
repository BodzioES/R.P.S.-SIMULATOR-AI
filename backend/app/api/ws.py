from fastapi import APIRouter, WebSocket

from ..sim.sessions import handle_connection

ws_router = APIRouter()


@ws_router.websocket("/ws")
async def ws_endpoint(websocket: WebSocket):
    await handle_connection(websocket)
