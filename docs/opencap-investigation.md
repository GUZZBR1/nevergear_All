# Investigação: OpenCap × NeverGear

Data: 2026-12-07. Fontes: READMEs e código dos repos no GitHub (API `gh`), e o abstract do paper OpenCap Monocular (arXiv 2603.24733).

## Verificado

| Afirmação | Resultado | Fonte |
|---|---|---|
| OpenCap Processing é Apache 2.0 | confirmado | `stanfordnmbl/opencap-processing`, licença da API |
| OpenCap Monocular é PolyForm Noncommercial 1.0.0; uso comercial exige acordo separado | confirmado | `utahmobl/opencap-monocular`, LICENSE e README |
| SMPL (usado pelo Monocular) é só para pesquisa não comercial | confirmado | README do Monocular, seção de terceiros |
| Erro angular médio de 4,8° | confirmado: MAE nos graus rotacionais; 3,4 cm na translação da pelve. Validado em caminhada, agachamento e sentar-levantar | abstract arXiv 2603.24733 |
| Boxe e tênis não validados | consistente: o abstract só valida os três movimentos acima | abstract |
| Saltos não suportados de forma confiável | **não confirmado**: não aparece no abstract nem no README | — |
| Monocular roda "em nuvem" | parcial: o README também descreve instalação local (conda, Ubuntu, driver NVIDIA ≥ 520) | README |
| Processing exige OpenSim (conda) e compilação C++/CasADi | confirmado | README do Processing e de OpenSimAD |
| Processing baixa sessões da nuvem OpenCap com autenticação | confirmado | `example_kinetics.py` (usa `session_id`) |
| Simulação muscular não precisa de placa de força: usa esferas de contato no modelo | confirmado | README de OpenSimAD ("Add contact spheres"); placas são opcionais (`Examples/ForcePlateIntegration`) |
| Modelo musculoesquelético: `LaiUhlrich2022.osim` | confirmado | `opensimPipeline/Models/` no `opencap-core` |
| Os 16 marcadores da escala MMPose existem no nosso tracker (22 keypoints Halpe26) | confirmado | `Setup_scaling_LaiUhlrich2022_mmpose.xml` × `web_proto/browser/data/config.json` |
| MediaPipe é Apache 2.0; `@mediapipe/tasks-vision` 1.3.0 publicado; modelos de pose acessíveis | confirmado | API do GitHub, npm, cabeçalhos HTTP |
| WHAM (código) é MIT | confirmado; **pesos e dependência de SMPL não verificados** | LICENSE do `yohanshin/WHAM` |

## Lacunas reais (bloqueiam o objetivo)

1. **2D → 3D.** Escala e cinemática do modelo Lai usam posições 3D. O NeverGear dá só 2D, e sem profundidade a escala e a cinemática inversa não são únicas.
2. **Cinemática inversa no navegador.** O OpenSim (C++) não roda no navegador. Reimplementar a IK exigiria um parser do `.osim` e um otimizador próprio.
3. **Dinâmica muscular no navegador.** OpenSimAD exige compilação C++, CasADi e OpenSim. Não é viável no navegador no curto prazo.
4. **Impacto muscular por atividade.** Só existe por simulação muscular (offline) ou por tabela publicada. Qualquer número nosso é estimativa e precisa de rótulo.

## Implicações de licença

- **Não portar código nem pesos do OpenCap Monocular** (PolyForm Noncommercial).
- **Não usar SMPL** sem licença comercial.
- **OpenCap Processing (Apache 2.0)** pode ter matemática portada com atribuição e NOTICE. Não é necessário no curto prazo.
- **Modelo Lai**: licença do `.osim` não verificada. Antes de distribuir, checar a fonte do modelo.

## Proposta de arquitetura (a validar)

- **Navegador:** tracking 2D (feito) → 3D via landmarks 3D do MediaPipe (a medir) → visualização com Three.js.
- **Offline:** escala, IK e dinâmica com OpenSim (Python), a partir de TRC e `.mot` exportados pelo navegador. Não portar OpenSimAD.

## Próximas medidas (sem código ainda)

1. Medir a concordância entre landmarks 3D do MediaPipe e os ângulos 2D do RTMPose nos 12 quadros. Sem gabarito, só mede concordância, não acurácia.
2. Testar compatibilidade de formato: gerar um TRC a partir de dados 3D e rodar a IK do OpenSim offline com o `LaiUhlrich2022.osim`. Isso exige ambiente OpenSim (conda).
3. Verificar licença dos pesos do WHAM e do `.osim` Lai.

## Medição: MediaPipe × RTMPose nos 12 frames (2026-12-07)

Script: `cd web_proto && npm run bench:mediapipe` (`MP_MODEL=full|heavy`, `MP_CONF=0.5|0.2`). Compara cada pessoa do MediaPipe com a pessoa do RTMPose mais próxima pelo quadril (até 120 px). Não há gabarito: mede concordância, não acurácia.

| Modelo | Limiar | Frames com pessoa | Pares comparados | Knee dir. (mediana / p90) | Knee esq. (mediana / p90) |
|---|---|---|---|---|---|
| full | 0.5 | 1 de 12 | 1 | 1.9° / 1.9° | 2.2° / 2.2° |
| full | 0.2 | 10 de 12 | 11 | 4.5° / 27.7° | 16.7° / 100.9° |
| heavy | 0.5 | 1 de 12 | 1 | 0.2° / 0.2° | 2.7° / 2.7° |
| heavy | 0.2 | 10 de 12 | 12 | 15.6° / 92.1° | 33.6° / 90.4° |

Leitura: com limiar padrão, o MediaPipe quase não detecta a pessoa neste clipe, que tem duas pessoas, uma pulando e uma andando, com contraluz. Com limiar baixo, ele detecta mais, mas com erros grandes. Não há evidência de que ele substitua o RTMPose em 2D neste vídeo. Não medido: a causa dos erros grandes (pareamento errado ou erro do modelo) e o desempenho em outros vídeos. Com 12 frames de um clipe só, o resultado vale só para este clipe.

## Modelo Lai lido sem OpenSim (2026-12-07)

`LaiUhlrich2022.osim` (opencap-core): 35 coordenadas (pelve, quadril, joelho, tornozelo, subtalar, MTP, lombar, braço, cotovelo, antebraço) e 80 elementos de músculo (contagem por regex). O `<MarkerSet>` do modelo base está **vazio**: os marcadores entram na etapa de escala. Por isso a compatibilidade de nomes (16 de 16) é com a escala, não com o modelo em si. A cinemática inversa precisa de posições 3D, que o nosso tracker não produz.

Não foi rodado OpenSim: sem um TRC 3D, a IK não tem entrada. Esse é o próximo bloqueio, depois de um clipe controlado.
