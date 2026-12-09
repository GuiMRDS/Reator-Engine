# Estudo: kimi-k3-in-c

Leitura do [kimi-k3-in-c](https://github.com/FareedKhan-dev/kimi-k3-in-c) no commit `b26ee82` (16/11/2026): `docs/ARCHITECTURE.md`, `docs/PERFORMANCE.md`, `docs/TUNING.md`, `docs/data/`, `src/cache/k3_cache.c`, `src/io/` e `tools/sim_cache.py`.

**Origem dos números.** Os números marcados **[kimi]** são medições do próprio kimi-k3-in-c, nas máquinas dele (EPYC 7763 com 124 vCPU, NVMe de 3,2 GB/s; e uma estação com NVMe de 4,6 GB/s), copiados dos arquivos citados. Os marcados **[cálculo]** são contas nossas sobre esses números ou sobre o `config.json` de um modelo, com a conta ao lado. Nada aqui foi medido na nossa máquina; isso começa no PR 6.

## Resumo

1. O kimi-k3-in-c lê do disco, **a cada token, o tronco inteiro (108,81 GB) e os Experts escolhidos (25,83 GB)**. O tronco é 4,2× os bytes e 2,9× o tempo [kimi]. No Kimi K3, a alavanca principal é o tronco, não os Experts.
2. O cache LRU de Experts fica em **0,0 % de retenção até ~36 GB de cache** [kimi]: o roteador é treinado para espalhar o uso, e top-16 de 896 por camada deixa pouco para a recência aproveitar.
3. A distância entre LRU e Belady no `PERFORMANCE.md` mostra que existe padrão, mas **no trace de recomputação** esse padrão é em boa parte o **ciclo** da recomputação, o pior caso clássico do LRU. Não prova que existam ligações previsíveis na geração token a token. É isso que a fase 1 mede.
4. **Num modelo como o Qwen3-30B-A3B a situação se inverte**: o tronco tem ~1,5 bilhão de parâmetros e cabe na RAM, e os Experts são quase todo o tráfego de disco [cálculo]. O teto de ganho de uma política de Experts lá é bem maior que no Kimi K3.
5. Do código, aproveitamos **ideias e o simulador**: busca em lote na ordem do disco, estado "em leitura" no slot, leitura alinhada sem cache do sistema, LRU/Belady do `sim_cache.py`. Os kernels, o leitor de safetensors e o MXFP4 são do Kimi K3 e não servem para GGUF.

## 1. Como os pesos saem do disco

| Parte | Tamanho | Onde fica | Fonte |
|---|---:|---|---|
| Experts roteados | 1,45 TB | sempre no disco, lidos por demanda, MXFP4 | [kimi] `ARCHITECTURE.md` |
| Tronco denso (atenção, FFN densa da camada 0, Experts compartilhados) | 108,81 GB | fixo na RAM **ou** lido em fluxo | [kimi] |
| Embeddings, norma final, `lm_head` | 4,70 GB | sempre na RAM | [kimi] |
| Estado recorrente (93 camadas) | 626 MB | sempre na RAM | [kimi] |

**Tronco** (`src/io/k3_trunk.c`). O `tools/pack_trunk.py` copia os tensores de cada camada para um arquivo único, `trunk.bin`, cada camada num trecho contíguo. Carregar uma camada é uma leitura (`pread`) de um endereço conhecido, em pedaços de 64 MiB, com `O_DIRECT`. O código explica: o tronco é a única coisa que o cache de páginas do sistema **não consegue** ajudar, porque é varrido inteiro a cada token. As camadas que cabem no orçamento ficam **fixas** (prefixo fixo); as outras passam por um anel de 2 posições, e a camada L+1 é lida enquanto a L calcula. Como a ordem é sempre a mesma, essa pré-carga é perfeita, e LRU seria inútil, porque uma varredura cíclica derruba o LRU.

**Experts** (`src/io/k3_load.c`, `src/cache/k3_cache.c`):

- No checkpoint do Kimi K3, os três pesos de um Expert (`w1`, `w2`, `w3`, com as escalas) ficam **contíguos**: um Expert é **uma leitura de 17.547.264 bytes**. Se não estiverem contíguos, o código cai para seis leituras espalhadas.
- O cache é um conjunto de slots de tamanho fixo com LRU linear ("algumas centenas de comparações contra uma leitura de 17,55 MB não é onde o tempo vai").
- **Busca em lote** (`cache_getmany`), quando o roteador escolhe os top-16 de uma camada:
  1. reserva os slots em série, marcando cada um como `INFLIGHT`;
  2. ordena as leituras **pela posição no disco**, transformando buscas espalhadas numa varredura quase só para frente;
  3. lê tudo em paralelo (OpenMP), dividindo cada Expert em pedaços para que a camada não espere a leitura mais lenta (medido por eles: a cauda custava 1,29× da banda);
  4. só publica os slots que chegaram inteiros.
- O estado `INFLIGHT` existe por causa de um erro real: dois Experts do mesmo lote receberam o mesmo slot e o modelo multiplicou lixo. Isso só apareceu no modelo real, nunca nos testes, porque nenhum teste exercitava o cache em fluxo. **Lição para nós:** o Simulador precisa de testes com leituras em andamento.
- **Não há previsão de Experts.** O que o código chama de "prefetch" é a busca em lote dos Experts que o roteador **já escolheu** para a camada atual. A única pré-carga de verdade é a do tronco (camada L+1).

## 2. Por que o LRU de Experts quase não ajuda abaixo de ~36 GB

A escada de memória [kimi] (`docs/PERFORMANCE.md`, `docs/data/memory-ladder.tsv`): de 28 a 1.344 slots, uma variação de 48× no tamanho do cache, a retenção de Experts fica em **exatamente 0,0 %** e os bytes de Experts por token em **exatamente 25,83 GB**. Só com ~36 GB de cache a retenção sobe para ~30 % (18,11 GB/token).

| RAM total | cache de Experts | acerto de Experts | GB lidos/token | s/token |
|---:|---:|---:|---:|---:|
| 8 GB | 0,49 GB | 0,0 % | 25,83 | 32,69 |
| 32 GB | 10,80 GB | 0,0 % | 25,83 | 31,44 |
| 64 GB | 23,59 GB | 0,0 % | 25,83 | 28,60 |
| 96 GB | 36,39 GB | 29,9 % | 18,11 | 24,40 |

(Na tabela, GB lidos/token são só os bytes de Experts; o s/token é o total, com o tronco.)

**Por quê.** O roteador do Kimi K3 é treinado com *Quantile Balancing*, que achata de propósito o uso dos Experts. Com 16 de 896 escolhidos por camada (1,8 %) e nenhum subconjunto quente, um token raramente repete os Experts do anterior, e o cache esquece cada Expert antes de ele voltar. Um token pede 1.472 Experts (92 camadas × 16) [kimi]. Com 28 slots, o cache é menor que um token: tudo é expulso antes de voltar [cálculo: 28 < 1.472].

## 3. A distância entre LRU e Belady: existe padrão, mas de que tipo

O `sim_cache.py` reproduz o trace `tests/fixtures/expert_trace.bin` [kimi, `docs/data/expert-cache-capacity.txt`]:

| cache | slots | LRU | Belady |
|---:|---:|---:|---:|
| 8 GB | 455 | 36,2 % | 39,4 % |
| 32 GB | 1.823 | 36,2 % | 49,0 % |
| 64 GB | 3.647 | 36,2 % | 61,7 % |
| 128 GB | 7.294 | 49,2 % | 84,6 % |
| 192 GB | 10.941 | 90,0 % | 90,0 % |

O Belady sobe aos poucos enquanto o LRU fica parado de 8 a 64 GB. A distância (até 25 pontos em 64 GB) é o máximo que uma política de substituição melhor poderia ganhar **nesse trace**, e o próprio kimi conclui que "existe localidade explorável e o LRU não alcança".

**Por que isso não basta para nós:**

- O trace foi gravado em **recomputação completa**: a cada passo, o prefixo inteiro roda de novo. São 100.096 pedidos, 10.010 Experts distintos, ~68 tokens, e **90 % dos pedidos são repetições**; os Experts mais quentes aparecem 68 vezes, uma por passo [kimi].
- Esse acesso é um **ciclo**: a mesma sequência longa de Experts se repete a cada passo. Ciclo maior que o cache é o pior caso conhecido do LRU (expulsa sempre o que vai voltar primeiro), e é exatamente o que o Belady resolve sabendo o futuro. Por isso o LRU fica parado até o ciclo inteiro caber (10.010 Experts distintos cabem em 10.941 slots, 192 GB) e então salta de 49 % para 90 % [cálculo, a partir da tabela].
- Logo, boa parte da distância LRU–Belady nesse trace vem da **recomputação**, não de ligações entre Experts. O próprio arquivo do kimi avisa que os números são "limites superiores, não previsões", e que a geração token a token terá bem menos reutilização.
- Já conferido pelo usuário: nesse trace, o Grafo de ligações e a simples popularidade dão **o mesmo resultado**, coerente com um trace cujo padrão dominante é "o mesmo conjunto de novo".

**O que fica de positivo:** o padrão existe e é grande o bastante para um oráculo explorar. A pergunta da fase 1 é se, **token a token**, parte desse padrão é previsível sem saber o futuro (camada L → L+1, token t → t+1).

## 4. Quanto do tempo por token é tronco e quanto é Experts

No Kimi K3 [kimi, `PERFORMANCE.md` e `TUNING.md`]:

- Por token, sem nada fixo na RAM: **108,81 GB de tronco** contra **25,83 GB de Experts**: 4,2× os bytes e, segundo o `PERFORMANCE.md`, 2,9× o tempo. Ou seja, os Experts são **~26 % do tempo de leitura** [cálculo: 1 / (1 + 2,9)].
- Na mesma memória total (128 GB), dar a RAM ao tronco em vez do cache de Experts foi **1,69×** mais rápido (28,38 → 16,80 s/token), e a configuração mais rápida tinha 0,0 % de acerto de Experts. São amostras únicas contra uma variação de 33 % entre execuções idênticas; a direção é sustentada por 12 pontos (Spearman −0,886 e −0,714).
- Com o **tronco inteiro na RAM** (estação de 720 GB, NVMe de 4,6 GB/s): 5,59 s/token, com 2,48 s/token de cálculo do tronco [kimi, `docs/data/speed-2026-08.md`]. Ler 25,83 GB de Experts a 4,6 GB/s levaria 5,6 s [cálculo], praticamente o tempo inteiro: com o tronco resolvido, **a leitura de Experts passa a ser o gargalo**.

**Teto de ganho de uma política de Experts:**

- **Kimi K3 com pouca RAM:** no máximo ~26 % do tempo de leitura, mesmo com acerto perfeito, porque o tronco domina. Por isso o kimi investe no tronco.
- **Kimi K3 com tronco fixo:** quase todo o tempo restante é leitura de Experts. O teto é alto, mas exige ~115 GB de RAM.
- **Qwen3-30B-A3B** [cálculo a partir do `config.json`: 48 camadas, hidden 2048, 32 cabeças de Q e 4 de KV com dimensão 128, 128 Experts com largura 768, top-8, vocabulário de 151.936]:
  - tronco: atenção ≈ 18,9 M parâmetros por camada × 48 ≈ 0,91 B; embeddings + `lm_head` ≈ 0,62 B; total **≈ 1,5 B parâmetros, ~0,9 GB em Q4_K_M**, cabe na RAM com folga;
  - Experts: 6.144 × 4,72 M ≈ **29 B parâmetros, ~17 GB**; um token usa 8 × 48 = 384 Experts, **~1 GB por token** se nada estiver em cache;
  - aqui, o tráfego de disco é **quase só Experts**, e o teto de ganho de uma política de Experts é quase o tempo inteiro de leitura.
  - Esses números são aproximados (o Q4_K_M mistura tipos de quantização); os exatos vêm dos cabeçalhos dos GGUF no PR 3.

## 5. O que dá e o que não dá para reaproveitar

| Peça | Reaproveita? | Por quê |
|---|---|---|
| `tools/sim_cache.py` (LRU, Belady, pinned + LRU) | **Sim, adaptado** (PR 7) | É o núcleo do nosso Simulador. Cuidado: o Belady dele **pode recusar** guardar um Expert (bypass); para comparar com justiça, rodamos LRU e Belady com a mesma regra de admissão, e mostramos as duas versões do Belady. |
| Regras de honestidade do `pinned_lru` | **Sim** | O Expert fixo ainda precisa ser lido uma vez; um perfil escolhido no próprio trace é teto, não previsão. Viram regras do nosso Simulador (o perfil vem só da parte de treino). |
| Busca em lote ordenada por posição no disco, pedaços paralelos, slot `INFLIGHT` | **Sim, como desenho** (fase 2) | Independe do modelo. O Simulador modela a fila do disco com essa ordem. |
| Tronco fixo + anel com pré-carga de L+1 | **Sim, como desenho** | Vale para qualquer modelo; no Qwen3 o tronco cabe todo e vira "tudo fixo". |
| Leitura alinhada sem cache do sistema (`O_DIRECT`) | **Com ressalva** | No Windows é `FILE_FLAG_NO_BUFFERING` (o `k3_portable_io.h` já faz a ponte). A discussão #18758 do llama.cpp mediu mmap mais rápido que leitura direta para MoE, e a #28187 viu um cache próprio com O_DIRECT perder para o cache do sistema. O `disk_bench.py` mede os dois caminhos (PR 6). |
| Leitor de safetensors (`k3_st.c`) | **Não** | Lê o formato do Kimi K3; nossos modelos estão em GGUF. |
| Kernels (`k3_ops.c`: KDA, MLA com atenção residual, SiTU-GLU, matmul MXFP4) | **Não** | São específicos da arquitetura do Kimi K3. Qwen3 e OLMoE usam atenção GQA/MHA, SwiGLU e quantizações K (Q4_K, Q6_K). |
| Layout de um Expert | **Não diretamente** | No Kimi, um Expert é um trecho contíguo (1 leitura). No GGUF, `ffn_gate_exps`, `ffn_up_exps` e `ffn_down_exps` são três tensores 3D separados: **um Expert são 3 leituras distantes**, a menos que o arquivo seja reorganizado. O Simulador cobra as 3 leituras e tem a variante contígua (decisão 14). |
| `tests/fixtures/expert_trace.bin` | **Só como conferência** | Recomputação em lote; serve para checar que nosso LRU dá o mesmo número que o `sim_cache.py`, nunca para resultado. |
| Disciplina de medição (dados brutos em `docs/data/`, variação entre execuções idênticas, "replique antes de concluir") | **Sim** | Já é regra nossa (`docs/data/README.md`). |

## O que isso muda no plano

- Nada nas decisões; reforça três delas: só usar traces token a token (3), cobrar 3 leituras por Expert (14) e adaptar o `sim_cache.py` (17).
- Acrescenta um cuidado ao Simulador: mostrar o Belady **com e sem** recusa de admissão, para a comparação com o LRU ser justa.
- Acrescenta uma métrica ao relatório: a **fração do tempo de leitura que é de Experts** em cada modelo, para dizer qual o teto de qualquer política antes de comparar políticas.
