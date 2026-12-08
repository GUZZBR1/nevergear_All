# MuJoCo WASM e a lei de força muscular

Data: 2026-12-08.

## Implementação

O navegador amostra `actuator_force` do próprio MuJoCo para cada pose nos estados de ativação 0 e 1. A diferença fornece a capacidade ativa dependente de comprimento e velocidade; a força em ativação zero preserva a componente passiva. O solver usa a matriz braço de momento × capacidade ativa e subtrai o torque passivo antes do ajuste. Não usa `ativação × f_max` como força.

O ajuste produz apenas um candidato diagnóstico. O produto retorna `estimability: unavailable`, não expõe ativações, forças musculares ou cargas internas e não injeta GRF heurística. O contrato exige forças externas medidas e identificabilidade antes de qualquer visualização de recrutamento.

## Verificação numérica

`web_proto/tests/check-mujoco-wasm.mjs` executa o modelo WASM MyoFullBody (`nq=129`, `nu=416`) e valida que os braços de momento vezes `actuator_force` reproduzem `qfrc_actuator`; também verifica a resposta afim entre ativação 0 e 1 no estado fixo testado. No Node local, `mj_forward + mj_inverse` mediu 0,92 ms/quadro e o ajuste diagnóstico 0,79 ms. O resíduo desse candidato foi 0,006; a checagem do mapa de força e da resposta Hill deu zero no limite numérico impresso. Isso verifica o cálculo, não a precisão das ativações humanas.

O teste usa 21 DoFs do mapa do modelo e, portanto, limita inferiormente a nulidade a 395 dimensões. No experimento offline com 10 direções de torque observadas, a nulidade foi de pelo menos 406. Ajuste de torque sozinho não identifica ativações individuais; resíduos baixos não mudam essa conclusão.

O ajuste de contato por altura de pé/centro de massa foi removido da rota de produto. O GRF do PhysioNet não foi alinhado de forma independente com a cinemática neste experimento, então não valida GRF nem altera o resíduo publicado.
