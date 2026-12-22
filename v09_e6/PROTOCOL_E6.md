# E6 — Controlos de política e ocupação comparável
Protocolo definido antes dos resultados da campanha. O objetivo é isolar o contributo incremental da decisão aprendida, sem presumir que o C-MARL é superior.

## 1. Dados e desenho
A coorte temporal T3 é idêntica à da V0.8r; treino 986 campanhas (119 positivas), validação 707 (24), teste 544 (23). Capacidades 32 e 128; 30 seeds (0–29), 10 passagens de treino, γ∈{0,0.9}, penalização∈{0,0.05} nos cinco métodos neurais. Sem perturbação de features. Os antigos resultados não são comparáveis diretamente com a nova ordenação. Não há novos dados independentes/prospetivos.

## 2. Controlos
Métodos neurais: ddqn (sem guard), regional_capacity, uniform_capacity, selective_capacity (regra dependente de capacidade) e adaptive_guard (guard fixo). Preserva a arquitetura Net, DDQN, hiperparâmetros e lógica de recompensa da V0.8r; separa o fluxo de aleatoriedade da aprendizagem.
Guard-only: guard_only_fixed aceita apenas quando ocupação u ≤ 0.25 e há slot; guard_only_capacity aceita apenas quando u ≤ min(0.75,0.15+C/512) e há slot. Nenhuma rede, rejeita sempre as decisões residuais. Quando C está saturado, todos rejeitam.
random_fill aceita todas as campanhas viáveis na ordem comum; historical_ranked preserva a antiga heurística de ordenar por risco histórico e aceitar até saturação, sendo o único comparador que reordena a lista (apenas análise descritiva, não controlo de ordem).
Calibração: random_none/fixed/capacity e history_none/fixed/capacity; cada guard corresponde ao da política aprendida. Fora do guard, random aceita com probabilidade p. History aceita com probabilidade q = p*r / [p*r+(1-p)*(1-r)] em que r=(h+1)/(n+2), h e n são desfechos positivos e observações anteriores do ativo, respetivamente (somente revelados depois da conclusão). Quando r=0.5, q=p. Esta heurística aumenta a probabilidade para maior risco observado, e tem endpoints p=0 e p=1. Todas as variantes usam a grelha p=0,0.05,...,1. A grelha é escolhida antes dos testes por simplicidade e resolução, não otimizada após os resultados.
A ordenação das campanhas por dia é gerada a partir do seed e da fase/passe; é independente de método, capacidade, ações, p e hiperparâmetros. O mesmo valor uniforme por candidato é fornecido às referências probabilísticas, mesmo se o guard força uma ação ou a capacidade está cheia. A exceção historical_ranked é explicitamente identificada. Os hashes SHA-256 permitem comparar a ordem efetiva por seed/fase e a sequência de ações. O hash dos pesos antes/depois das fases de avaliação confirma congelamento, mas os pesos não são arquivados.
Apenas atributos disponíveis ao iniciar a campanha e resultados anteriormente revelados são inputs; data de conclusão real e alvo são usados pelo simulador para libertar capacidade e computar resultados, não para escolher a campanha.

## 3. Calibração sem fuga de informação
1. Para cada método neural e capacidade, selecionar γ/penalização exclusivamente pela maior cobertura média dos 30 seeds de validação; desempates por menor γ e menor penalização.
2. Para cada neural, selecionar uma referência random e uma history com o mesmo guard. Na validação, escolher p que minimiza o desvio absoluto entre a ocupação média da referência e da neural, em slot-days. Empates: menor p. Escolha única por capacidade e método, nunca por seed e nunca baseada na cobertura de teste.
3. Congelar as escolhas antes de calcular/comparar resultados de teste. Não ajustar p pelo teste.
4. Informar diferença absoluta e relativa de ocupação em validação e teste. ±5% da ocupação neural é apenas um indicador descritivo predefinido de proximidade, não uma margem estatística de equivalência ou garantia. Se a diferença for elevada, não reclamar comparação com orçamento realizado equivalente. A grelha pode não permitir correspondência exata. A ocupação realizada é consequência das políticas, não um recurso exógeno imposto; matching por validação não estabelece causalidade populacional.

## 4. Inferência e critérios
Contrastes primários por capacidade:
- 4 variantes neurais com guard vs os seus guard-only correspondentes (mesma regra/ordem);
- as 5 variantes neurais vs random calibrado e history calibrado de mesmo guard (10 contrastes).
Total 28 contrastes emparelhados por seed para cada uma das 3 métricas: cobertura, slot-days e colapso (zero seleção). Diferença = neural − referência. Wilcoxon bilateral para cobertura e slot-days, McNemar exato binomial para colapso, Holm separadamente por métrica, efeito rank-biserial e intervalos bootstrap pontuais (5 000 reamostragens; seed 20261222). A inferência descreve variação entre seeds no mesmo conjunto de campanhas; não é incerteza de população independente.
Contrastes secundários: selective vs uniform e regional (4 por métrica: cobertura e slot-days), Holm em família separada.
Reportar também forced_acceptances, residual_acceptances, free_decisions, indisponibilidade, precisão e eficiência. Caso a política não efetue aceitações fora do guard, não atribuir ganhos à aprendizagem. Caso a cobertura aumente com maior ocupação, a melhoria não é automaticamente de eficiência.
Os resultados não constituem validação prospetiva, estatística confirmatória independente nem equivalência. Pretende-se reduzir a confusão metodológica identificada na V0.8.
