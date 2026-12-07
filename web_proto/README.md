# Sports2D: protótipo em tempo real

Duas versões do mesmo pipeline (mesmo contrato de dados, ver `Sports2D/realtime.py`):

- **Etapa 1 (servidor)**: o navegador manda quadros JPEG por WebSocket, o Python infere e devolve JSON. Página em `/`.
- **Etapa 2 (navegador)**: inferência local com `onnxruntime-web` (WebGPU, com fallback WASM), portada para TypeScript (`src/`). Página em `/browser/`. Não precisa de servidor de inferência.

## Setup (uma vez)

```bash
cd /home/gusta/Sports2D
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[web]"

cd web_proto
npm install
npm run build                                  # gera browser/app.js e copia browser/ort/
cp ~/.cache/rtmlib/hub/checkpoints/yolox_tiny_*.onnx browser/models/yolox_tiny.onnx
cp ~/.cache/rtmlib/hub/checkpoints/rtmpose-s_simcc-body7_pt-body7-halpe26_*.onnx browser/models/rtmpose_s_halpe26.onnx
cd ..
.venv/bin/python web_proto/export_fixtures.py  # gera browser/data/config.json e os fixtures de teste
```

Os `.onnx` são baixados pelo rtmlib na primeira execução do Python (cache em `~/.cache/rtmlib`).

## Rodar

```bash
cd /home/gusta/Sports2D
.venv/bin/uvicorn web_proto.server:app --host 127.0.0.1 --port 8000
```

- Etapa 1: abra `http://localhost:8000/`
- Etapa 2: abra `http://localhost:8000/browser/`

Use `localhost` (ou HTTPS): o navegador só libera a câmera em contexto seguro. O servidor envia COOP/COEP para `/browser`, o que habilita threads no WASM.

## Testes

```bash
cd web_proto
npm test          # paridade com o Python: detector, tracker, ângulos, OneEuro, contrato, regras
npm run e2e       # Chromium real com câmera falsa (precisa do servidor rodando)
```

`npm run e2e` usa o Playwright (`npx playwright-core install chromium`) e `tests/fixtures/fake_camera.y4m`. Gere esse arquivo a partir do `Sports2D/Demo/demo.mp4` com o script de fixtures, ou com `ffmpeg -i demo.mp4 -pix_fmt yuv420p fake_camera.y4m`.

## Limitações conhecidas

- Só modo `lightweight` (yolox_tiny + rtmpose-s, Halpe26), `det_frequency` do config, tracking `keypoints` ou `bbox` (sem `predict_displacement`).
- Sem correção de ângulo de solo e sem pós-processamento de sequência completa (só tempo real).
- Diferenças em relação ao Python: keypoints até ~0,8 px, ângulos até ~4° em segmentos curtos (pé), por arredondamento de resize e warp.
- ADM e repetições só fazem sentido com `visible_side` fixo (o modo `auto` inverte a convenção de sinal quando o sentido do movimento muda).
- Um tracker é compartilhado; no navegador cada aba tem o seu.
