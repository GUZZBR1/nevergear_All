import cv2
import numpy as np

from web_proto.server import MAX_FRAME_BYTES, MAX_FRAME_PIXELS, decode_frame


def test_decode_frame_rejects_empty_invalid_and_oversized_payloads():
    assert decode_frame(b'') is None
    assert decode_frame(b'not an image') is None
    assert decode_frame(b'x' * (MAX_FRAME_BYTES + 1)) is None


def test_decode_frame_accepts_jpeg_within_pixel_limit():
    image = np.zeros((32, 48, 3), dtype=np.uint8)
    ok, encoded = cv2.imencode('.jpg', image)
    assert ok
    decoded = decode_frame(encoded.tobytes())
    assert decoded is not None
    assert decoded.shape == image.shape


def test_decode_frame_rejects_decoded_image_over_pixel_limit(monkeypatch):
    monkeypatch.setattr(cv2, 'imdecode', lambda *_: np.zeros((MAX_FRAME_PIXELS + 1, 1, 3), dtype=np.uint8))
    assert decode_frame(b'valid enough payload') is None
