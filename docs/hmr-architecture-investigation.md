# Perfil local do pipeline InstantHMR

Data: 2026-12-08. Os testes foram executados em Chromium local com SwiftShader/Vulkan, sem GPU NVIDIA. A sessão Colab T4 foi encerrada a pedido do usuário.

## Resultados medidos

- O grafo InstantHMR FP16 misto falhou ao criar a sessão WebGPU com `Transpose requires f16 but the device does not support it`. YOLOX/RTMPose usaram WebGPU no adaptador de software; InstantHMR recuou para WASM.
- A inferência de tipos ONNX encontrou três `Transpose` com entrada FP16 (`/net/Transpose`, `/head/fit/Transpose` e `/head/fit/Transpose_1`). Esse inventário identifica candidatos; o log do runtime não determinou qual nó individual provocou a falha.
- Converter os tensores FP16 para FP32 removeu essa falha no adaptador local, mas aumentou o modelo de 58,7 MB para 83,4 MB (+42%). No Chromium de software, a rota FP32 marcou 0,43 FPS; a rota FP16 com fallback WASM marcou 1,95 FPS. Esses números não estimam desempenho em GPU física.
- Em CPU, 30 execuções com entrada fixa deram 40,4 ms para InstantHMR com otimização ONNX desligada e 30,0 ms com `all`. Para mhr-body, foram 8,08 e 8,03 ms. Um teste de paridade em um recorte produziu diferenças máximas de 0,0367 nas juntas 2D normalizadas e 1,42 mm nas juntas 3D do mhr-body; uma imagem não valida precisão humana.
- A lista estática do ORT WebGPU não contém `Max`/`Min` para InstantHMR e `Constant`/`Mod` para mhr-body. Isso não prova que esses operadores específicos causam fallback.

## Caminho no navegador

InstantHMR produz parâmetros MHR e juntas 2D; `mhr-body.onnx` reconstrói as juntas 3D. Não há saída de confiança por articulação. O worker agora mantém esses scores como desconhecidos (`null`) e calcula ângulos 2D da pose retornada pelo próprio HMR.

O profiler fica opt-in na URL: `?profile=1` coleta etapas de captura/conversão e kernels WebGPU após 60 quadros; `?mixed=1`, `?opt=disabled` ou `?opt=all` e `?graph=1` permitem comparar configuração de providers, otimizações e captura do grafo. O script `web_proto/tests/profile-browser.mjs` salva os percentis e logs; gere a câmera falsa com `python export_fixtures.py` antes de executá-lo.

**30 FPS, p95 <100 ms, GPU física e execução contínua de 10 minutos não foram demonstrados.** O teste com SwiftShader serve para diagnosticar compatibilidade e não para prever uma GPU compatível.
