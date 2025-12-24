import asyncio
import json
import websockets

clients = set()

async def handler(ws):
    clients.add(ws)
    try:
        async for _ in ws:
            pass
    finally:
        clients.discard(ws)  # safer than remove

async def broadcast(data):
    if not clients:
        return
    msg = json.dumps(data)
    to_remove = set()
    # Iterate over a copy of clients to avoid RuntimeError
    for c in clients.copy():
        try:
            await c.send(msg)
        except websockets.exceptions.ConnectionClosed:
            to_remove.add(c)
    # Remove disconnected clients
    for c in to_remove:
        clients.discard(c)


def start_server():
    return websockets.serve(handler, "127.0.0.1", 8765)
