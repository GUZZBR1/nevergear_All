# Validação exploratória com PhysioNet

Data: 2026-12-08. Dataset: `multimodal-gait-dataset`, subconjunto com 12 participantes.

Uma regressão de cinemática para amplitude de EMG foi avaliada com participantes retidos. A correlação foi 0,270 e o erro RMSE normalizado 0,321. Esse resultado é uma baseline preditiva de EMG; não mede força muscular nem valida o modelo biomecânico.

Os timestamps da plataforma de força não foram alinhados de forma independente com a cinemática e o EMG. Por isso, não foi calculado erro de GRF. A validação humana independente de recrutamento muscular permanece inconclusiva; nenhum dado de teste foi usado para treinamento.

Saídas e protocolo estão em `experiments/physionet_gait/` na worktree `feat/biomech-loop-3d-inspect`.
