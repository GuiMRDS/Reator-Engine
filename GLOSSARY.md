# Glossário — Reator Engine

Motor próprio que roda modelos MoE grandes com pouca memória, prevendo e pré-carregando do disco os próximos blocos.

## Modelo

**MoE** (_Mixture of Experts_):
Modelo em que cada camada tem muitos Experts e um Roteador escolhe poucos deles para cada token. A maior parte dos pesos fica nos Experts, mas só uma fração é usada por token.

**Expert** (_Expert_):
Uma rede pequena dentro de uma camada MoE, identificada pelo par camada + índice. É a unidade que o motor lê do disco e guarda no Cache.

**Expert compartilhado** (_SharedExpert_):
Expert que roda em todo token. Faz parte do Tronco, nunca é previsto.

**Roteador** (_Router_):
A parte da camada que dá uma nota a cada Expert e escolhe os top-k para o token. É ele que decide o que roda; a previsão só decide o que é lido antes.

**Tronco** (_Trunk_):
Tudo que roda em todo token: atenção, camadas densas, Experts compartilhados, embeddings. Lido em ordem fixa, camada após camada.

**Bloco** (_Block_):
Um pedaço de pesos lido do disco de uma vez: um Expert inteiro ou uma camada do Tronco.

## Dados

**Trace** (_Trace_):
O registro de quais Experts o Roteador escolheu em cada camada de cada token, durante uma geração real, junto com o prompt e o tipo de tarefa. Matéria-prima do Simulador e do Grafo.

**Grafo de ligações** (_LinkGraph_):
Grafo em que cada nó é um Expert e cada aresta diz com que frequência um Expert é escolhido logo depois de outro: na camada seguinte (ou duas adiante) do mesmo token, ou na mesma camada do token seguinte. Aprendido dos Traces; pode guardar contagens ou probabilidades normalizadas.

**Validação cruzada** (_CrossValidation_):
Separar os prompts em 5 partes: as políticas aprendem com 4 e são medidas na 5ª, revezando. O desvio entre as partes é a variação usada no critério de decisão.

**Perfil de conhecimento** (_KnowledgeProfile_):
O conjunto de Experts que um tipo de tarefa (código, conversa, matemática, português…) mais usa. Serve para Aquecer o Cache antes de começar.

## Memória e disco

**Orçamento de memória** (_MemoryBudget_):
O máximo de RAM (e VRAM) que o motor pode usar. É um limite duro: o motor falha com uma mensagem clara em vez de usar swap.

**Cache de Experts** (_ExpertCache_):
Os Experts que estão na memória agora. Uma Política decide quem sai quando falta espaço.

**Política** (_Policy_):
A regra que decide o que fica no Cache e o que é Pré-carregado: LRU, LFU, estática por frequência, pelo Grafo, ou Belady.

**Fase de prompt** (_Prefill_):
Quando o modelo lê o pedido inteiro, vários tokens de uma vez. Fica no Trace, marcada, mas fora das métricas principais, que usam só a geração token a token.

**Belady** (_Belady_):
A política ideal que sabe o futuro: tira do Cache o Expert que vai demorar mais para ser usado. Impossível na prática; serve de teto para comparar.

**Pré-carregamento** (_Prefetch_):
Ler do disco um Bloco antes de ele ser pedido, para a leitura acontecer enquanto o processador calcula outra coisa.

**Aquecer** (_Warm_):
Encher o Cache com os Experts de um Perfil de conhecimento antes da primeira pergunta.

**Acerto** (_Hit_):
Um Expert pedido pelo Roteador que já estava na memória. Um Expert que chegou do disco pelo Pré-carregamento a tempo conta como acerto; um que ainda estava sendo lido conta como espera.

**Simulador** (_Simulator_):
Programa que reproduz Traces contra uma Política e um Orçamento e conta acertos, bytes lidos e o tempo estimado de espera pelo disco. Não roda o modelo.
