# E-REDES V0.9 — Experiment E6

Framework experimental para o artigo "Cooperative Multi-Agent Reinforcement Learning for Adaptive Risk-Aware Monitoring of Electrical Distribution Networks".
Base: EREDES_Framework_V08r_Robustness(1).zip (E4/E5), validada também contra EREDES_Framework_V08(1).zip.
Os ficheiros originais da V0.8r (incluindo neural_v08.py, run_v08.py e integrated.csv) foram preservados.
O novo código E6 encontra-se em e6_core.py, run_v09.py, analysis_e6.py e test_e6.py. Consulte PROTOCOL_E6.md.

## Execução Ubuntu (um único launcher)
Extraia o ZIP para uma **pasta nova** e entre na pasta v07code. O script instala automaticamente uv, Python 3.12 isolado, dependências e PyTorch 2.7.1 CUDA 12.8 (o mesmo ambiente registado em E4/E5). Não precisa de sudo, nvcc ou de alterar o Python 3.14 de sistema. Requer Internet para a instalação, driver NVIDIA compatível e espaço para wheels/cache.

Teste recomendado das GPUs e integração completa (2 seeds, 1 epoch, C=32; 84 jobs, 40 neurais + 44 CPU):
    WORKERS=20 bash run_ubuntu.sh --smoke

Campanha final E6 (30 seeds, 10 epochs, duas capacidades):
    WORKERS=20 bash run_ubuntu.sh

Equivalente explícito:
    WORKERS=20 bash run_ubuntu.sh --capacities 32 128 --seeds 30 --epochs 10

Total exato 9 000 jobs, dos quais **1 200 neurais e 7 800 referências CPU**, e 27 000 registos de treino/validação/teste. Em duas GPUs, 1 worker neural por GPU + até 18 workers CPU (orçamento total 20). As referências CPU não carregam PyTorch. A maior parte das tarefas CPU é rápida; a duração total é dominada pelas 1 200 tarefas de treino neural. Não foi medida a duração na sua máquina.

Caso pretenda testar apenas as referências, sem instalar PyTorch:
    WORKERS=20 bash run_ubuntu.sh --smoke --baseline-only
Para execução sem GPUs (muito mais lenta; não é automática):
    WORKERS=20 bash run_ubuntu.sh --cpu

Configurações diferentes geram diretórios de resultados diferentes. Para retomar, use o mesmo comando e preserve results_v09/ e .venv; os JSON completos são reaproveitados e os incompletos recalculados. Não altere código, ambiente, flags ou ficheiros para retomar o mesmo run key.

ENTREGAR apenas RESULTS_FOR_ANALYSIS.zip após a execução **final**. O smoke gera RESULTS_SMOKE.zip e não serve como evidência científica. O modo baseline-only completo gera RESULTS_BASELINE_ONLY.zip.
O ZIP final inclui manifest/config, resultados individuais por job, métricas agregadas, hashes de decisões/ordenação/pesos, grelha de validação, comparadores calibrados, resultados emparelhados, testes estatísticos, hardware, versão de ambiente e logs.

## Validação local realizada
- Sintaxe Python/Bash, contagem exata do plano, integridade da coorte T3 (986/707/544 campanhas; 119/24/23 positivas).
- Cinco testes unitários, incluindo ordens comuns, endpoints de calibração e ausência de utilização do teste para escolher parâmetros. O teste neural usa um agente fictício APENAS para testar a canalização e os cálculos; não é uma execução de aprendizagem.
- Smoke real CPU: 44 jobs, 132 registos, CRC do ZIP verificado, auditoria concluída; retoma testada.
- PyTorch/CUDA não estava instalado localmente. Não foi testado treino neural real nem as GPUs neste ambiente. Execute primeiro o smoke completo na máquina Ubuntu.
- Os resultados de E1--E5 não são alterados; E6 é uma nova experiência retrospectiva com ordem de candidatos diferente. Não misturar os resultados E6 diretamente com E1--E5 sem identificar esta alteração.
