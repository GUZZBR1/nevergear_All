# Nevergear — Análise de Movimentos de Fisioterapia 2D no Navegador

Detecção de pose humana 2D, cálculo de ângulos articulares/segmentares, filtragem em tempo real e regras de fisioterapia (contagem de repetições, ADM e simetria) rodando diretamente no navegador.

## Arquitetura

- **Motor Python (`Sports2D/`)**: detecção de pose (`RTMLib`: `yolox_tiny` + `rtmpose_s_halpe26`), cálculo de ângulos (`compute_angles_for_person`), filtragem (`OneEuro`, `Butterworth`, etc.) e módulo em tempo real (`Sports2D/realtime.py`).
- **Protótipo Web (`web_proto/`)**:
  - **Etapa 1 (`/`)**: servidor FastAPI + WebSocket que recebe frames da webcam e retorna keypoints e ângulos em JSON.
  - **Etapa 2 (`/browser/`)**: inferência e cálculo 100% client-side no navegador via `onnxruntime-web` (WebGPU / WASM) + TypeScript (`web_proto/src/`).

## Instalação e Execução

Consulte [web_proto/README.md](web_proto/README.md) para o passo a passo completo de setup, download dos modelos `.onnx`, execução do servidor e testes.

```bash
cd /home/gusta/Sports2D
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[web]"

cd web_proto
npm install
npm run build
cd ..

.venv/bin/uvicorn web_proto.server:app --host 127.0.0.1 --port 8000
```

- **Client-side (no navegador):** `http://localhost:8000/browser/`
- **Via servidor (WebSocket):** `http://localhost:8000/`

## Licença

BSD 3-Clause License — veja [LICENSE](LICENSE).
