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
import threading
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
# Bounds for POST /api/dynamics: the solver runs a per-frame optimization, so
# an unbounded `steps` list is a CPU/memory DoS vector.
MAX_DYNAMICS_BYTES = 10 * 1024 * 1024
MAX_DYNAMICS_STEPS = 3000
DYNAMICS_TIMEOUT_S = 120


def _jpeg_dimensions(data):
    """Return (width, height) from a JPEG SOF marker, or None if not found.

    Lets decode_frame reject oversized images from the header alone, before
    cv2.imdecode allocates the full bitmap (decompression-bomb guard).
    """
    if len(data) < 4 or data[0] != 0xFF or data[1] != 0xD8:
        return None
    # SOF markers (excludes DHT C4, JPG C8, DAC CC).
    sof_markers = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
                   0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}
    i = 2
    while i + 1 < len(data):
        if data[i] != 0xFF:
            return None
        marker = data[i + 1]
        if marker == 0xFF:  # padding byte
            i += 1
            continue
        if marker == 0xD9 or marker == 0xDA:  # EOI / SOS: no SOF before scan data
            return None
        if marker == 0x01 or 0xD0 <= marker <= 0xD8:  # standalone markers, no length
            i += 2
            continue
        if i + 3 >= len(data):
            return None
        seg_len = (data[i + 2] << 8) | data[i + 3]
        if seg_len < 2:
            return None
        if marker in sof_markers:
            # payload: precision(1), height(2 BE), width(2 BE)
            if i + 9 > len(data):
                return None
            height = (data[i + 5] << 8) | data[i + 6]
            width = (data[i + 7] << 8) | data[i + 8]
            return (width, height)
        i += 2 + seg_len
    return None


def decode_frame(data):
    """Decode a bounded image payload; return None for invalid or oversized frames."""
    if not data or len(data) > MAX_FRAME_BYTES:
        return None
    # The /ws protocol is JPEG only (web_proto/index.html). Refuse anything else
    # before OpenCV decodes it, and check the size from the JPEG header so an
    # oversized image is rejected before the bitmap is allocated.
    if len(data) < 2 or data[0] != 0xFF or data[1] != 0xD8:
        return None
    dims = _jpeg_dimensions(data)
    if dims is None or dims[0] * dims[1] > MAX_FRAME_PIXELS:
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
_DYNAMICS_BUSY = threading.Lock()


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
    content_length = request.headers.get('content-length')
    if content_length is not None and content_length.isdigit() and int(content_length) > MAX_DYNAMICS_BYTES:
        return JSONResponse({'error': 'request body too large'}, status_code=413)
    # Count bytes while streaming: Content-Length can be absent (chunked bodies),
    # and request.json() would read the whole body before any limit applies.
    raw = bytearray()
    async for chunk in request.stream():
        raw += chunk
        if len(raw) > MAX_DYNAMICS_BYTES:
            return JSONResponse({'error': 'request body too large'}, status_code=413)
    try:
        body = json.loads(raw)
    except ValueError:
        return JSONResponse({'error': 'request body must be valid JSON'}, status_code=400)
    if not isinstance(body, dict) or not isinstance(body.get('steps'), list) or not body['steps']:
        return JSONResponse({'error': 'steps must be a non-empty list'}, status_code=400)
    if len(body['steps']) > MAX_DYNAMICS_STEPS:
        return JSONResponse({'error': f'steps exceeds the {MAX_DYNAMICS_STEPS}-frame limit'}, status_code=400)
    if not all(isinstance(step, dict) for step in body['steps']):
        return JSONResponse({'error': 'every step must be an object'}, status_code=400)
    fps = body.get('fps', 30.0)
    if not isinstance(fps, (int, float)) or isinstance(fps, bool) or not 1 <= fps <= 120:
        return JSONResponse({'error': 'fps must be a number between 1 and 120'}, status_code=400)
    try:
        solver = _get_dynamics_solver()
    except ModuleNotFoundError as exc:
        return JSONResponse({'error': f'MuJoCo/myo_sim not installed: {exc.name}'}, status_code=501)
    # One solver at a time. The worker thread releases the lock when the solver really
    # finishes, so a request that hit the timeout keeps it until the CPU work ends.
    if not _DYNAMICS_BUSY.acquire(blocking=False):
        return JSONResponse({'error': 'dynamics solver is busy, retry later'}, status_code=503)

    def run():
        try:
            return solver(body)
        finally:
            _DYNAMICS_BUSY.release()

    loop = asyncio.get_running_loop()
    try:
        future = loop.run_in_executor(DYNAMICS_EXECUTOR, run)
    except BaseException:
        _DYNAMICS_BUSY.release()
        raise
    try:
        payload = await asyncio.wait_for(future, timeout=DYNAMICS_TIMEOUT_S)
    except asyncio.TimeoutError:
        return JSONResponse({'error': 'dynamics computation timed out'}, status_code=504)
    except ValueError as exc:
        return JSONResponse({'error': str(exc)}, status_code=400)
    except Exception:
        logging.exception('Dynamics computation failed.')
        return JSONResponse({'error': 'dynamics computation failed'}, status_code=500)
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
