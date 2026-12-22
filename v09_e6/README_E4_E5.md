# E-REDES V0.8r — E4/E5: robustez a informação em falta

Versão derivada da V0.8 utilizada em E3. Não substitui os resultados E1–E3.
Extrair o ZIP para um diretório novo. Entrar em v07code e executar:

    WORKERS=20 bash run_ubuntu.sh --groups robustness --seeds 30 --epochs 10 --methods historical ddqn regional_capacity uniform_capacity adaptive_guard selective_capacity --capacities 32 128

O launcher original instala Python 3.12 isolado via uv, dependências e PyTorch CUDA 12.8; mantém a utilização de uma tarefa neural por GPU e até 20 processos CPU para as referências. Requer ligação à Internet na instalação e driver NVIDIA compatível. Não necessita de nvcc. A execução pode ser retomada com o mesmo comando e configuração, desde que os resultados individuais sejam conservados.

Total esperado: 8 820 jobs (8 400 neurais + 420 históricos), 26 460 linhas train/validation/test. Cada método tem uma condição limpa, três probabilidades de máscara Bernoulli por característica (10/20/40%), três blocos de quatro características anulados (asset, regional, continuity); cada condição tem C=32 e C=128 e 30 seeds. Apenas o test é perturbado; treino à capacidade fixa, não a capacidade variável de E3. A regra de capacidade e o 13.º valor (capacidade codificada) não são mascarados. Algumas características repetem-se nos blocos não mascarados.

Única alteração de cálculo face à V0.8: neural_v08.py separa o RNG de mascaramento do RNG que ordena as campanhas (SeedSequence([seed, 20261221])). O mesmo seed gera a mesma sequência de máscaras em cada cenário, preservando a ordenação de cada treino/avaliação. Caso limpo não é alterado por esta mudança. Não misturar resultados de robustez de versões anteriores. Não é um modelo de ruído físico.

Na análise: selecionar (gamma, penalty) exclusivamente pela média de cobertura da validação limpa, por método e capacidade; aplicar esse par às sete condições. Comparações emparelhadas por seed, diferenças de cobertura, ocupação e inatividade; intervalos bootstrap e Wilcoxon/Holm. A referência histórica, que ignora x, deve ser invariável às máscaras com RNG separado; desvios exigem auditoria. As experiências ainda não constituem validação prospetiva.

Entregar RESULTS_FOR_ANALYSIS.zip gerado automaticamente no fim da execução. Não entregar só summary.csv: são necessários config.json, runs.csv, metrics.csv e registros individuais.

Validação local: sintaxe Python e bash e independência dos fluxos aleatórios; não foi executada a campanha CUDA nesta máquina.
