# Investigação: MyoSuite Assets + Modelos Musculoesqueléticos de Membros Superiores

Data: 2026-12-07.

## 1. Inspeção real do `fullbody_muscles_skin.glb`

Baixado via `npm run models:myosuite` (`scripts/fetch-myosuite.mjs`) de `myohub/myosuite-assets` (Hugging Face), com tamanho e SHA-256 verificados:

| Arquivo | Tamanho | Uso |
|---|---|---|
| `web/models/myosuite/fullbody_muscles_skin.glb` | 27,9 MB | Atlas HD (416 músculos) + pele (`Skin`) no mesmo rig |
| `web/models/myosuite/fullbody_atlas_light.glb` | 10,4 MB | Atlas leve (~260k vértices, sem pele) para performance no browser |

Estrutura medida no chunk JSON do `fullbody_muscles_skin.glb`:
- **417 malhas**: 1 malha `Skin` + 416 malhas musculares individuais (nomenclatura BodyParts3D com sufixo `[FJ...]`, ex: `Acromial part of right deltoid [FJ1467]`).
- **1 skin** com **62 joints**: `pelvis`, `lumbar1..5`, `torso`, `head`, `clavicle_l/r`, `scapula_l/r`, `humerus_l/r`, `radius_l/r`, `ulna_l/r`, `lunate_l/r`, falanges das mãos, `femur_l/r`, `patella_l/r`, `tibia_l/r`, `talus_l/r`, `calcn_l/r`, `toes_l/r`.
- **0 malhas ósseas visíveis**: os ossos existem só como `joints` do esqueleto. Para exibir ossos no Three.js, será necessário importar malhas ósseas (ex: do `myo_sim` ou BodyParts3D) e vinculá-las aos mesmos 62 joints.
- **2 materiais** no GLB (compartilhados). Para colorir músculos individualmente por ativação no Three.js, será preciso clonar/instanciar materiais ou usar atributos por malha.

### Licença e atribuição
- **CC BY 4.0** (BodyParts3D © DBCLS, Mitsuhashi et al. 2009, via `human-atlas` MIT; pele adaptada de MakeHuman/MPFB CC0 1.0). Permite uso comercial com atribuição explícita.

---

## 2. Modelos musculoesqueléticos de membros superiores (boxe e tênis)

O modelo padrão do OpenCap (`LaiUhlrich2022.osim`) tem 80 músculos nos membros inferiores, mas aciona ombro/cotovelo/lombar apenas com **atuadores de torque ideal** (sem músculos de membros superiores). Abaixo os principais projetos investigados para suprir membros superiores:

| Projeto / Modelo | Escopo | Músculos / DoFs | Licença | Prós e Limitações para Boxe/Tênis |
|---|---|---|---|---|
| **MyoSim / MyoSuite (`MyoArm` + `MyoFullBody`)** (`MyoHub/myo_sim`, `MyoHub/myosuite`) | Braço completo (clavícula à mão) e corpo inteiro | `MyoArm`: 63 músculos, 38 DoFs; `MyoFullBody`: 416 músculos, 123 DoFs | Apache 2.0 (código/modelos MyoSuite) + CC BY 4.0 (assets visuais) | **Melhor alinhamento com nossa stack.** Já usa o mesmo esqueleto do `fullbody_muscles_skin.glb`, roda em MuJoCo (muito mais rápido que OpenSim) e já foi usado em tarefas esportivas (ex: tênis de mesa no MyoChallenge). |
| **OpenCap ISB Shoulder** (`opencap-core`) | Corpo inteiro com complexo do ombro ISB | Ombro 6 DoFs + corpo escapulotorácico; acionamento padrão ainda focado em torque | Apache 2.0 (`opencap-core` / `opencap-processing`) | Recomendado pelo próprio OpenCap para arremesso/tênis por melhorar a cinemática escapulotorácica, mas não traz músculos de membros superiores prontos no pipeline `OpenSimAD` padrão. |
| **Thoracoscapular Shoulder Model** (Seth et al., 2019 — SimTK `thoracoscapular`) | Ombro e cintura escapular | Articulação escapulotorácica fisiológica + músculos escapulares/glenoumerais (trapézio, serrátil anterior, deltoide, manguito rotador) | Open-source acadêmico (checar termos no pacote SimTK antes de uso comercial) | Referência ouro em OpenSim para movimentos acima da cabeça (saque no tênis, golpes altos no boxe) porque não acopla artificialmente a escápula ao úmero. Exige integração com tronco/membros inferiores para cadeia cinética completa. |
| **MoBL-ARMS** (Saul et al., 2015 / Holzbaur — SimTK, `CEINMS-RT/UpperLimbModel`) | Clavícula, escápula, ombro, cotovelo, antebraço e punho | ~50 unidades musculotendíneas (Hill-type), 15 DoFs | **Não-comercial** (BSD 3-Clause com cláusula non-commercial na distribuição SimTK) | Muito validado e base original de vários modelos derivados (inclusive parte do `MyoArm`), mas a **restrição não-comercial** bloqueia uso direto em produto comercial sem licença separada, e usa ritmo escapular acoplado por padrão. |
| **MyoConverter** (`MyoHub/myoconverter`) | Pipeline de conversão OpenSim 4.x (`.osim`) → MuJoCo (`.xml`) | Converte geometria, wrapping e parâmetros musculares | Apache 2.0 | Ponte prática caso precisemos trazer um modelo OpenSim validado (ex: Seth 2019) para o ecossistema MuJoCo/MyoSuite. |

## 3. Aprofundamento: por que `MyoSuite / MyoSim` é o melhor encaixe (e a pegadinha arquitetural)

Verificado diretamente via API do GitHub:
- `MyoHub/myosuite`: **Apache 2.0**
- `MyoHub/myo_sim`: **Apache 2.0** (contém `myo_sim/models/meshes` com as malhas ósseas do mesmo rig)
- `myohub/myosuite-assets`: **CC BY 4.0**

### Por que vence as alternativas
1. **Licença comercialmente segura:** sem cláusula non-commercial (diferente do `MoBL-ARMS` no SimTK e do `OpenCap Monocular`).
2. **Cadeia cinética completa para boxe e tênis:** `MyoFullBody` (416 músculos, 123 DoFs) e `MyoBimanualArm` (126 músculos) cobrem pernas + tronco + ombro + braço no mesmo modelo.
3. **Alinhamento 1:1 com o visual:** `fullbody_muscles_skin.glb` e as malhas ósseas de `myo_sim/models/meshes` compartilham os mesmos 62 joints do `myoMimicFullbody-v0`.

### A pegadinha arquitetural (MuJoCo vs OpenSim)
- **OpenSim/OpenCap** é *Inverse Dynamics / Static Optimization* (cinemática 3D → torques → otimização de forças musculares), mas o modelo padrão (`LaiUhlrich2022`) não tem músculos nos membros superiores.
- **MyoSuite/MuJoCo** é nativamente *Forward Dynamics*. Para extrair forças musculares a partir de cinemática 3D nele, há dois caminhos:
  1. **Dinâmica Inversa + QP no MuJoCo (`mj_inverse` + `data.actuator_moment`):** determinístico, leve (sem treinar RL), equivalente à otimização estática do OpenSim, usando a geometria e braços de momento do próprio `MyoFullBody`.
  2. **MuscleMimic (política RL de imitação):** retargeting da cinemática 3D (Mink/GMR ou mocap bodies) + política neural acionando os 416 músculos Hill-type; mais complexo de rodar, mas já validado contra EMG em movimentos dinâmicos.

## 4. Evidência medida na worktree (`feat/myosuite-assets`)

### 4.1 Ossos do `myo_sim` + Viewer Three.js (`src/avatar.ts`)
- `scripts/export-myosim-bones.py`: exportou **102 geoms ósseos** do `myofullbody` (`myo_sim` Apache 2.0) agrupados nos **62 joints** exatos do `fullbody_muscles_skin.glb` → `web/models/myosuite/fullbody_bones.glb` (5,22 MB).
- `tests/check-avatar.mjs`: validou `anglesToJointRotations`, `activationToColor` e o mapeamento de 7/7 famílias musculares reais do `MyoFullBody` contra as 417 malhas do `fullbody_muscles_skin.glb`.

### 4.2 Benchmark 3D monocular (`tests/bench-3d-monocular.mjs`, 12 frames da fixture)
| Modo | Frames detectados | Pares | Erro 2D mediano (px) | Estabilidade 3D — CV% comprimento ósseo (fem/tib/hum/arm) |
|---|---|---|---|---|
| MediaPipe `full-frame (full, 0.5)` | 1 / 12 | 1 | 3,4 | — |
| MediaPipe `full-frame (full, 0.2)` | 10 / 12 | 11 | 6,9 | 28,9% / 13,4% / 24,4% / 26,0% |
| MediaPipe `full-frame (heavy, 0.2)` | 10 / 12 | 12 | 8,4 | 34,0% / 27,8% / 33,2% / 15,4% |
| MediaPipe `rtmpose-crop (full, 0.5)` | 0 / 12 | 0 | — | — |
| MediaPipe `rtmpose-crop (full, 0.2)` | 0 / 12 | 0 | — | — |

Leitura: o detector do MediaPipe falha em crops apertados em contraluz (0/12), e em full-frame com limiar baixo o comprimento 3D dos ossos varia **13,4% a 34,0%** em apenas 12 frames — instável demais para alimentar derivadas de aceleração (`mj_inverse`). Conclusão: manter o RTMPose para detecção/tracking 2D e, para 3D confiável em câmera única, avaliar lifters 2D→3D dedicados sobre keypoints (ex: RTMPose3D / MotionBERT-lite) ou triangulação com 2 câmeras.

### 4.3 Dinâmica muscular (`scripts/mujoco-muscle-dynamics.py`)
- Modelo: `myofullbody` (`myo_sim` 0.2.5 + `mujoco` 3.17.0, 416 músculos Hill-type, 10 DoFs rastreados da fixture).
- Método: `mj_inverse` (torques articulares) + `mj_rnePostConstraint` (cargas articulares internas em Newtons) + otimização estática limitada (`scipy.optimize.lsq_linear`, `0 <= a <= 1`).
- Resultado nos 12 frames: convergiu em 12/12 frames, erro residual relativo médio de torque `0.2573`, 26 músculos ativos no frame 0, exportado em `web/models/myosuite/sample_heatmap.json` e carregável diretamente no viewer Three.js.

## 5. Próximos passos

1. **Visualização imediata (Three.js):** começar pelo `fullbody_atlas_light.glb` (10,4 MB) ou `fullbody_muscles_skin.glb` (27,9 MB), já prontos em `web/models/myosuite/`, mapeando os 62 joints do rig.
2. **Dinâmica de membros superiores (boxe e tênis):**
   - **Caminho principal (comercialmente seguro e alinhado ao GLB):** usar **`MyoFullBody` / `MyoArm` (MyoSuite/MuJoCo)** para simulação muscular offline ou via servidor, evitando o bloqueio de licença do `MoBL-ARMS` e a falta de músculos superiores no `LaiUhlrich2022.osim`.
   - **Caminho OpenSim/OpenCap:** usar o modelo **ISB Shoulder** do OpenCap para cinemática 3D do ombro e, se precisar de forças musculares no OpenSim, avaliar o **Thoracoscapular Shoulder (Seth 2019)** (verificando licença antes de uso comercial).
3. **Lacuna mantida:** qualquer estimativa de força muscular exige primeiro **cinemática 3D** (hoje o NeverGear produz 2D) e validação contra referência (EMG ou simulação validada).
