# Recrutamento muscular: resultados e identificabilidade

Data: 2026-12-08. Scripts e saídas reproduzíveis estão em `experiments/` na worktree de evidências.

## Resultado principal

No modelo MyoFullBody há 416 atuadores e, no experimento de torque observado, no máximo 10 direções independentes. A nulidade é de pelo menos 406. Ajuste de torque sozinho não identifica ativações individuais: sinergias de posto 2 reproduziram o torque sintético com erro quase zero, mas tiveram correlação negativa com as ativações retidas para teste.

A otimização estática foi comparada com o modelo de força Hill do próprio MuJoCo. Usando força em ativação 0/1 por pose, o resíduo sintético caiu de 1,55–1,62 na aproximação `ativação × f_max` para 1,1e-6–1,6e-6. A identidade força generalizada–torque do MuJoCo fechou abaixo de 1e-16. Esses resultados verificam a lei e o ajuste sintético; não validam recrutamento humano.

## Dados humanos

No conjunto de membros superiores, a regressão temporal com participantes retidos atingiu correlação 0,503 e nRMSE 0,352 ao prever amplitude de EMG superficial. O erro mediano de início foi 360 ms, o de término 560 ms e 5% dos eventos foram perdidos. Isso prevê amplitude EMG, não força muscular. A MLP não foi treinada.

No subconjunto PhysioNet com participantes retidos, a regressão cinemática atingiu correlação 0,270 e nRMSE 0,321. Os timestamps da plataforma de força não foram alinhados independentemente; portanto, não há métrica válida de erro de GRF.

OpenSim Moco não convergiu para o caso de corpo inteiro porque faltavam coordenadas e cargas completas. O exemplo de atuador reserva executado não continha músculos. MuJoCo Warp e treinamento neural em GPU não foram executados.

## Decisão de produto

O navegador mantém `estimability: unavailable` para ativações, forças, comprimentos, velocidades e cargas internas. A interface só aceita heatmaps com estimativas explicitamente validadas e com o contrato completo; os resultados atuais não satisfazem essa condição.
