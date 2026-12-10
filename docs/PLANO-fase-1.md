# Plano da Fase 1 — decisões

Pergunta da fase: **prever os próximos Experts por um Grafo de ligações reduz a leitura do disco o bastante para valer a pena construir o motor?**

Decisões tomadas com o usuário em 9/12/2026, antes de qualquer código.

## Escopo

| # | Decisão |
|---|---|
| 1 | O motor da fase 2 é **só CPU**. A GPU fica fora da fase 1. |
| 2 | Gravador próprio em C++ sobre a libllama, com commit fixado do llama.cpp. O código do `llama-moe-trace` (arXiv 2608.18261) é só referência; transformers é plano B para validar o OLMoE. |
| 3 | Métricas principais só da **geração token a token**. A fase de prompt fica no trace, marcada, numa tabela à parte. |
| 4 | Geração **gulosa** (temperatura 0) como base; 20 % dos prompts também a 0,7, para checar se a conclusão muda. |
| 5 | Modelos: OLMoE-1B-7B (validação) → **Qwen3-30B-A3B** (principal, onde vale o critério) → Qwen3.6-35B-A3B (256 Experts). Qwen3-Next-80B só se pedido. |
| 6 | O orçamento de cache conta só Experts roteados. Tronco e Expert compartilhado ficam fixos, fora da porcentagem; cada orçamento aparece também em GB. |
| 7 | "Variação entre execuções" = desvio entre as 5 partes da validação cruzada. O critério só passa com ganho maior que **2 desvios**, nos orçamentos que cabem na máquina. |
| 8 | Traces ficam locais em `D:\reator-engine-data\traces\`; o repositório guarda hash e tamanho. |
| 9 | Pull requests empilhados, sem merge. |

## Medição

| # | Decisão |
|---|---|
| 10 | Compilar só para CPU (CMake + w64devkit no `D:`). Vulkan só se a gravação completa do Qwen3-30B passar de ~8 h; nesse caso, comparar uma amostra CPU × GPU. |
| 11 | Tempo de cálculo medido no Qwen3-30B **Q3_K_S** (cabe na RAM) com `llama-bench`, e variado de 0,5× a 2× no Simulador. |
| 12 | Linha de referência real: llama.cpp com mmap, só CPU, no Qwen3-30B Q4_K_M, em tokens/s. |
| 13 | O Pré-carregamento usa o mesmo orçamento; variante com 5 % reservado para pré-cargas. |
| 14 | Ler um Expert custa **3 leituras** (gate, up e down em tensores separados no GGUF); variante com Experts contíguos. |
| 15 | Prompts de um turno, com o modelo de chat, escritos pelo Claude: 40 por tipo (código, português, inglês, matemática, conversa). Sem forçar além do fim; o relatório diz quantos pararam antes de 128 tokens. |
| 16 | Perfil de tarefa em duas variantes: tipo pelo rótulo e tipo **detectado** pelo roteamento da fase de prompt. |
| 17 | LRU e Belady adaptados do `tools/sim_cache.py` do kimi-k3-in-c, com cabeçalho de origem. |

## Máquina

| # | Decisão |
|---|---|
| 18 | Medir o SSD SATA (`C:`) com um arquivo temporário de 4 GB, apagado no fim; não roda se sobrar menos de 5 GB livres. |
| 19 | Gravações longas rodam sozinhas, em segundo plano e com retomada por prompt, só com ≥ 12 GB de RAM livre e nenhum modelo carregado no Reator; senão, para e avisa. |
| 20 | Downloads em `D:\reator-engine-data\models\` (~61 GB): OLMoE Q8_0, Qwen3-30B Q4_K_M e Q3_K_S, Qwen3.6-35B Q4_K_M. Cache do Hugging Face e do uv também no `D:`. |
| 21 | Gráficos em PNG gerados por `tools/report.py` a partir dos CSVs, com tabela embaixo. Nenhum número digitado à mão. |

## Critério de decisão

**Vale continuar** se, no Qwen3-30B-A3B lendo do NVMe e contra o LRU com o mesmo orçamento, o melhor Grafo de ligações:

- reduzir os **bytes lidos por token em ≥ 20 %**, ou
- **esconder ≥ 30 % do tempo de leitura** atrás do cálculo,

com margem maior que 2 desvios entre as partes, nos orçamentos que cabem na máquina.

**Não vale** se o ganho ficar dentro da variação; o relatório diz então para onde os dados apontam (fixar o Tronco, popularidade estática, reorganizar Experts no disco, quantização).

## Mudanças decididas depois

| Data | Decisão |
|---|---|
| 10/12/2026 | O trace principal do Qwen3-30B é gravado no **Q3_K_S**, junto com os mesmos 20 prompts no Q4_K_M (temperatura 0). Se os Experts escolhidos coincidirem em **≥ 90 %** (por camada e por token, onde o contexto é igual), o critério usa o Q3_K_S e o RESULTADOS registra a sobreposição. Se coincidirem menos, o Q4_K_M é gravado completo. |
| 10/12/2026 | A gravação com camadas na GPU (Vulkan) foi pedida, mas não roda nesta máquina: o Controle Inteligente de Aplicativos do Windows bloqueia o gerador de shaders do build e os binários oficiais com Vulkan. Ele não foi desligado, porque é uma configuração de segurança do usuário. A gravação segue só na CPU. |
| 10/12/2026 | Limite de RAM livre das gravações da Fase 1 baixado de 12 para **9 GB** (decisão 19): mesmo com tudo fechado, o Windows deixa ~10 GB livres. O Q3_K_S fica um pouco maior que a memória livre e o resto é lido do NVMe; grava mais devagar, com a mesma saída. |
| 10/12/2026 | O `llama-bench` também é bloqueado pelo mesmo controle. O tempo de cálculo (decisão 11) passa a ser medido pela própria gravação e pelo `llama-completion`. |

## Pull requests

1. Estrutura, LICENSE/NOTICE, docs base e CI
2. Estudo do kimi-k3-in-c (`docs/ESTUDO-kimi-k3-in-c.md`)
3. Formato do trace, leitor e testes
4. Gravador C++ e relatório da validação no OLMoE
5. Prompts
6. Medições de disco e de cálculo
7. Simulador, políticas e testes
8. Traces gravados, `docs/RESULTADOS-fase-1.md` e ADR 0001

## Trabalhos relacionados que pesaram no plano

- arXiv 2608.18261 (dez/2026): traces do Qwen3-30B-A3B pelo eval-callback do llama.cpp; LRU com 13,4 % dos Experts acerta 65,9 %, Belady 79,1 %; sem previsão L → L+1. Alerta: `ffn_moe_topk` não é contíguo.
- mbolt (llama.cpp #18758): reorganizar Experts por coativação reduziu leituras a frio; pré-carga preditiva não funcionou.
- llama.cpp #28187: cache próprio com O_DIRECT perdeu para o cache de páginas do sistema; pré-carga em segundo plano piorou 29 %.
- moe-autopilot: lista estática de Experts quentes na VRAM, +10 % a +32 % em GPUs grandes.
