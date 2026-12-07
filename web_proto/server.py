#!/usr/bin/env python
# -*- coding: utf-8 -*-
'''
    Real-time web prototype: the browser sends webcam frames (JPEG) over a WebSocket,
    the server returns the keypoints, angles and visible side as JSON (no image back).

    Run from the repository root:
        .venv/bin/uvicorn web_proto.server:app --host 127.0.0.1 --port 8000
    Then open http://localhost:8000 in the browser.

    Protocol (/ws):
    - server -> client, once after connecting: {"type": "meta", ...} (see Sports2D/realtime.py meta)
    - client -> server: one binary message per frame (JPEG bytes)
    - server -> client, one per frame received: {"type": "frame", ...} or {"type": "error", "message": ...}
    The client sends the next frame only after receiving the reply (backpressure).
'''

import asyncio
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from Sports2D.realtime import FrameSession, default_config, get_engine, meta, process_frame


HERE = Path(__file__).resolve().parent
CONFIG = default_config()
# One worker: the pose tracker is stateful and must not run two frames at once.
EXECUTOR = ThreadPoolExecutor(max_workers=1)
logging.basicConfig(level=logging.INFO)
MAX_FRAME_BYTES = 5 * 1024 * 1024
MAX_FRAME_PIXELS = 1920 * 1080


def decode_frame(data):
    """Decode a bounded image payload; return None for invalid or oversized frames."""
    if not data or len(data) > MAX_FRAME_BYTES:
        return None
    frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None or frame.shape[0] * frame.shape[1] > MAX_FRAME_PIXELS:
        return None
    return frame


@asynccontextmanager
async def lifespan(app):
    # Load the models before accepting clients, so the first frame is not slow.
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(EXECUTOR, get_engine, CONFIG)
    logging.info('Pose model loaded. Ready.')
    yield
    EXECUTOR.shutdown(wait=False)


app = FastAPI(title='Sports2D realtime prototype', lifespan=lifespan)
# Browser-only version (onnxruntime-web): static files, no inference on the server
app.mount('/browser', StaticFiles(directory=HERE / 'browser', html=True), name='browser')


@app.middleware('http')
async def cross_origin_isolation(request, call_next):
    # Lets the browser use SharedArrayBuffer (multi-threaded WASM) for the /browser app
    response = await call_next(request)
    if request.url.path.startswith('/browser'):
        response.headers['Cross-Origin-Opener-Policy'] = 'same-origin'
        response.headers['Cross-Origin-Embedder-Policy'] = 'require-corp'
    return response


@app.get('/')
def index():
    return FileResponse(HERE / 'index.html')


_SOLVE_DYNAMICS = None
DYNAMICS_EXECUTOR = ThreadPoolExecutor(max_workers=1)


def _get_dynamics_solver():
    global _SOLVE_DYNAMICS
    if _SOLVE_DYNAMICS is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location('mujoco_muscle_dynamics', HERE / 'scripts/mujoco-muscle-dynamics.py')
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _SOLVE_DYNAMICS = mod.solve_sequence
    return _SOLVE_DYNAMICS


@app.get('/api/myosuite/available')
def myosuite_available():
    """Report whether the optional MyoSuite GLB asset is present without triggering a 404."""
    glb = HERE / 'browser/models/myosuite/fullbody_muscles_skin.glb'
    return {'available': glb.is_file()}


@app.post('/api/dynamics')
async def post_dynamics(request: Request):
    body = await request.json()
    if not isinstance(body, dict) or not isinstance(body.get('steps'), list) or not body['steps']:
        return JSONResponse({'error': 'steps must be a non-empty list'}, status_code=400)
    try:
        solver = _get_dynamics_solver()
    except ModuleNotFoundError as exc:
        return JSONResponse({'error': f'MuJoCo/myo_sim not installed: {exc.name}'}, status_code=501)
    loop = asyncio.get_running_loop()
    try:
        payload = await loop.run_in_executor(DYNAMICS_EXECUTOR, lambda: solver(body))
    except ValueError as exc:
        return JSONResponse({'error': str(exc)}, status_code=400)
    return JSONResponse(payload)


@app.websocket('/ws')
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    loop = asyncio.get_running_loop()
    session = FrameSession() # tracking and smoothing state of this client only
    try:
        await websocket.send_text(json.dumps({'type': 'meta', **meta(CONFIG)}))
        while True:
            data = await websocket.receive_bytes()
            frame = decode_frame(data)
            if frame is None:
                await websocket.send_text(json.dumps({'type': 'error', 'code': 'invalid_frame', 'message': 'Frame is invalid or exceeds limits'}))
                continue
            try:
                result = await loop.run_in_executor(EXECUTOR, lambda: process_frame(frame, CONFIG, session))
            except Exception as error:
                logging.exception('Frame processing failed.')
                await websocket.send_text(json.dumps({'type': 'error', 'code': 'processing_failed', 'message': 'Frame processing failed'}))
                continue
            await websocket.send_text(json.dumps({'type': 'frame', **result}))
    except WebSocketDisconnect:
        logging.info('Client disconnected.')
