"""Regression: /api/dynamics enforces its body limit even without Content-Length.

Only the paths that answer before the MuJoCo solver runs are exercised here,
so the test does not need MuJoCo installed.
"""
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

pytest.importorskip('httpx')
from fastapi.testclient import TestClient  # noqa: E402

import web_proto.server as server  # noqa: E402


def _chunked(payload: bytes, piece: int = 1 << 20):
    for i in range(0, len(payload), piece):
        yield payload[i:i + piece]


def test_chunked_body_over_limit_is_rejected():
    client = TestClient(server.app)
    too_big = b'{"steps": [' + b'0,' * (server.MAX_DYNAMICS_BYTES // 2 + 10) + b'0]}'
    resp = client.post('/api/dynamics', content=_chunked(too_big),
                       headers={'content-type': 'application/json'})
    assert resp.status_code == 413


def test_busy_solver_returns_503_and_lock_is_released(monkeypatch):
    client = TestClient(server.app)
    monkeypatch.setattr(server, '_get_dynamics_solver', lambda: (lambda body: {'ok': True}))
    body = {'steps': [{}]}

    assert server._DYNAMICS_BUSY.acquire(blocking=False)  # simulate a solver still running
    try:
        assert client.post('/api/dynamics', json=body).status_code == 503
    finally:
        server._DYNAMICS_BUSY.release()

    # Once free, the solver runs and the worker releases the lock afterwards.
    resp = client.post('/api/dynamics', json=body)
    assert resp.status_code == 200
    assert server._DYNAMICS_BUSY.acquire(blocking=False)
    server._DYNAMICS_BUSY.release()


def test_invalid_json_is_400():
    client = TestClient(server.app)
    resp = client.post('/api/dynamics', content=b'{not json',
                       headers={'content-type': 'application/json'})
    assert resp.status_code == 400
