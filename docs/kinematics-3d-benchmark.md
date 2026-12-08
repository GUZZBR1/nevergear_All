# Cinemática 3D no navegador: evidências locais

Data: 2026-12-08. Os testes abaixo verificam geometria sintética e integração de código; não constituem validação de precisão clínica.

## O que foi verificado

- `kinematics3d.ts` calcula frames anatômicos 3D, quaternions e flexão/abdução/rotação axial. Testes sintéticos cobrem posição neutra, boxe, tênis, corrida, oclusão e singularidade de membro estendido; a rotação axial não observável é marcada `indeterminate`.
- `check-lift3d.mjs` verifica recuperação geométrica de profundidade em dados sintéticos, preservação do comprimento ósseo e continuidade do sinal de Z.
- `check-pipeline.mjs` compara o pipeline Sports2D com a referência Python em 12 quadros: erro máximo de keypoint 0,8 px, erro máximo de ângulo 4,1° e erro máximo de ângulo calculado novamente a partir do contrato arredondado 0,7°.
- O solver ISB puro mediu 0,0072 ms/quadro no teste local Node. Essa medição é apenas o custo do solver; não inclui inferência, transferência ou renderização.
- O Chromium headless local sem GPU física ficou entre 1,5 e 3,0 FPS no pipeline completo, conforme configuração. O menor tempo de inferência observado foi 53 ms/quadro; a renderização SwiftShader limitou a taxa total.

## Limites

Não há medida independente de MPJPE humano para a integração atual de InstantHMR. A projeção sintética garante consistência com a geometria gerada, não recuperação da profundidade real. O lifter monocular e suas rotações permanecem estimativas; o solver retorna `indeterminate` onde os landmarks não identificam o grau de liberdade.

30 FPS e latência ponta a ponta p95 abaixo de 100 ms continuam sem demonstração em hardware compatível. A execução do Chromium foi feita localmente com software; a sessão Colab GPU foi encerrada.
