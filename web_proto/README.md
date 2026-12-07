# Sports2D: protótipo em tempo real

Duas versões do mesmo pipeline (mesmo contrato de dados, ver `Sports2D/realtime.py`):

- **Etapa 1 (servidor)**: o navegador manda quadros JPEG por WebSocket, o Python infere e devolve JSON. Página em `/`.
- **Etapa 2 (navegador)**: inferência local com `onnxruntime-web` (WebGPU, com fallback WASM), portada para TypeScript (`src/`). Página em `/browser/`. Não precisa de servidor de inferência. A inferência roda num Web Worker (`src/worker.ts`); a página só captura e desenha.

## Setup (uma vez)

Execute os comandos a partir da raiz do repositório, exceto os comandos `npm`, executados em `web_proto/`:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[web]"

cd web_proto
npm ci
npm run build                                  # gera browser/app.js, browser/worker.js e copia browser/ort/
npm run models:myosuite                        # opcional: baixa assets 3D MyoSuite para o viewer Three.js
cp ~/.cache/rtmlib/hub/checkpoints/yolox_tiny_*.onnx browser/models/yolox_tiny.onnx
cp ~/.cache/rtmlib/hub/checkpoints/rtmpose-s_simcc-body7_pt-body7-halpe26_*.onnx browser/models/rtmpose_s_halpe26.onnx
cd ..
.venv/bin/python web_proto/export_fixtures.py  # gera browser/data/config.json e os fixtures de teste
```

Os `.onnx` são baixados pelo rtmlib na primeira execução do Python (cache em `~/.cache/rtmlib`).

## Rodar

A partir da raiz do repositório:

```bash
.venv/bin/uvicorn web_proto.server:app --host 127.0.0.1 --port 8000
```

- Etapa 1: abra `http://localhost:8000/`
- Etapa 2: abra `http://localhost:8000/browser/`

Use `localhost` (ou HTTPS): o navegador só libera a câmera em contexto seguro. O servidor envia COOP/COEP para `/browser`, o que habilita threads no WASM.

## Testes e benchmarks

```bash
cd web_proto
npm test             # verificações de paridade com o Python
npm run typecheck     # TypeScript sem emissão
npm run build         # compilação do app e worker
npm run bench         # benchmark WASM no Chromium headless
npm run e2e           # E2E com Chromium, câmera falsa e servidor rodando
```

O E2E precisa do servidor em outra janela e do Chromium para Playwright Core (`npx playwright-core install chromium`). Gere os modelos e fixtures com `.venv/bin/python web_proto/export_fixtures.py` a partir da raiz do repositório; isso também cria `web_proto/tests/fixtures/fake_camera.y4m`. O benchmark requer Chromium disponível no PATH.

## Perfis de desempenho (navegador)

Painel "Desempenho" em `/browser/`:

- **Padrão**: valores do config (`det_frequency` 4, captura 640x480, várias pessoas, sem bbox pela pose). É o que os testes de paridade medem.
- **Fisioterapia · PC fraco**: detector a cada 15 quadros, 1 pessoa (a principal: a que tem bbox sobreposta no quadro anterior, senão a maior perto do centro), bbox pela pose com 20 % de margem usando só os keypoints válidos, captura 480x360. Se nenhuma pessoa ficar confiável, o detector roda no quadro seguinte (fallback).
- Os controles são independentes: perfil e captura só mudam com a câmera parada; detector, 1 pessoa e bbox pela pose valem na hora.

O contrato entre o motor e a aplicação está em `src/provider.ts` (`PoseProvider`, `PersonPose`: `keypoints`, `scores`, `angles`, `visible_side`). Um provider mais leve (por exemplo MediaPipe lite, se algum PC ficar abaixo de 12 FPS em WASM) só precisa implementar essa interface.

## Limitações conhecidas

- Só modo `lightweight` (yolox_tiny + rtmpose-s, Halpe26), tracking `keypoints` ou `bbox` (sem `predict_displacement`).
- Os modos de desempenho (1 pessoa, bbox pela pose) não existem no Python; o padrão continua idêntico ao Python.
- Sem correção de ângulo de solo e sem pós-processamento de sequência completa (só tempo real).
- Diferenças em relação ao Python: keypoints até ~0,8 px, ângulos até ~4° em segmentos curtos (pé), por arredondamento de resize e warp.
- ADM e repetições só fazem sentido com `visible_side` fixo (o modo `auto` inverte a convenção de sinal quando o sentido do movimento muda).
- No servidor, o motor de inferência é compartilhado e as chamadas são serializadas; o tracking e a suavização ficam em `FrameSession` por conexão. O navegador mantém um motor/estado por aba.
