# Visão — Nevergear

## Objetivo Central

Reproduzir **qualquer movimento humano**, independentemente do esporte, exercício ou gesto motor, **em tempo real** sobre um modelo anatômico 3D completo no navegador — visualizando os **músculos envolvidos**, suas **ativações estimadas**, **ossos**, **articulações** e **cargas biomecânicas**.

O sistema **não deve depender** de:
- listas de exercícios predefinidos;
- classificadores específicos por esporte;
- processamento posterior (*batch*) em servidor.

A interpretação do movimento deve emergir da **geometria 3D** e da **biomecânica**, sem precisar saber previamente qual esporte ou exercício está sendo praticado.

---

## Princípios e Prioridades

### 1. Cinemática 3D Completa (Prioridade #1 — Desbloqueio Principal)
- Superar a limitação atual de ângulos 2D no plano sagital (10 DoFs de flexão/extensão).
- Cobrir **flexão, extensão, abdução, adução e rotações axiais** ao longo da cadeia cinética completa (membros inferiores, pelve/tronco, cintura escapular e membros superiores).
- Priorizar **uma única webcam** (3D monocular), mantendo a arquitetura compatível com múltiplas câmeras no futuro.
- Reutilizar algoritmos e modelos já comprovados de lifting 2D→3D / pose 3D monocular antes de inventar heurísticas próprias.

### 2. Integração Anatômica Completa (`MyoFullBody`)
- Mapear **todos** os músculos (416 malhas), ossos (62 joints / geoms ósseos) e articulações disponíveis no `MyoFullBody` (`myo_sim` + `fullbody_muscles_skin.glb` + `fullbody_bones.glb`).
- Eliminar mapeamentos parciais por regex e tabelas incompletas de segmentos.
- Manter rastreabilidade 1:1 entre atuadores do modelo biomecânico, malhas visuais e articulações.

### 3. Dinâmica Muscular em Tempo Real no Navegador
- Investigar como portar, simplificar e otimizar a matemática do **MuJoCo**, **MyoSim** e **OpenCap** (cinemática inversa, dinâmica inversa, braços de momento e otimização estática/dinâmica) para execução **local no navegador** (WebAssembly / WebGPU / TypedArrays), sem depender de servidor Python.

### 4. Física de Contato e Cargas Externas
- Investigar estimativas de **forças de reação do solo (GRF)**, **equilíbrio** (centro de massa / base de suporte), **torques articulares**, **cargas internas** e **recrutamento muscular** em movimentos com apoio, impacto ou transferência de peso.
- Tratar explicitamente casos com cargas externas desconhecidas (ex.: halteres, adversário, equipamento).

### 5. Generalização por Geometria e Biomecânica
- Nenhum fluxo central deve exigir seleção prévia de "tipo de exercício" ou "esporte".
- Regras específicas (contagem de repetições, ADM, feedback clínico/esportivo) são camadas opcionais sobre a representação biomecânica universal, nunca pré-requisitos do motor.

### 6. Validação Científica e Honestidade Epistêmica
- Distinguir explicitamente na arquitetura e na interface o que é:
  1. **Observável** (ex.: keypoints 2D na imagem, tempo, confiança da detecção);
  2. **Estimado** (ex.: pose 3D monocular, torques via dinâmica inversa, ativações musculares por otimização estática, GRF estimada);
  3. **Indeterminado** (ex.: articulação ocluída, carga externa não medida, músculo sem observabilidade de torque).
- **Nunca gerar mapas musculares fictícios** ou colorir músculos por heurística cosmética sem base biomecânica.

### 7. Filosofia *tinygrad*
- Mínimo de código, mínimo de dependências, mínimo de abstrações.
- Máximo de eficiência, clareza matemática e capacidade computacional.
- Contribuir de forma limpa, incremental e reproduzível para a `upstream` (`GUZZBR1/nevergear_All`).

---

## Sequência de Execução

1. **Estabilizar com a `upstream` e estabelecer baseline reproduzível:** alinhar branch/estado do repositório, garantir build e testes verdes com setup claro e reproduzível.
2. **Resolver a Cinemática 3D monocular:** investigar profundamente soluções comprovadas (modelos ONNX/WebGPU, lifters 2D→3D, IK 3D) antes de implementar; substituir o acoplamento sagital 2D por cinemática 3D completa.
3. **Completar o mapeamento anatômico `MyoFullBody`:** substituir regex parcial por mapeamento completo e determinístico de todos os músculos, ossos e joints.
4. **Trazer dinâmica muscular + física de contato para tempo real no navegador:** portar/otimizar o solver biomecânico para execução local, com distinção explícita entre observável, estimado e indeterminado.
