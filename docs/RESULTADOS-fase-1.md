# Resultados da Fase 1

**Pergunta:** usar o Grafo de ligações para pré-carregar do disco os Experts das próximas camadas reduz ou esconde a leitura o bastante para justificar o motor da Fase 2?

**Resposta curta:** a pré-carga pelo grafo dá um ganho **modesto e frágil**. Ela deixa a geração 7 % a 21 % mais rápida, mas só no NVMe e só com orçamentos de 5 % a 20 %. Mesmo assim, lê de 25 % a 70 % mais bytes que o LRU, e fica pior que o LRU no SATA e no HD. O Belady, que é o cache ideal sem pré-carga, ganha do grafo em todos os cenários. **O maior espaço está em decidir o que fica na memória, não em adivinhar o que buscar.** Essa hipótese é testada na Fase 1.5 (`docs/PLANO-fase-1-5.md`).

Todos os números abaixo vêm de `docs/data/`. O comando de cada um está ao lado do arquivo. O resumo enviado para análise em 12/12/2026 traz os mesmos números.

## 1. O que foi medido

| Item | Valor | Fonte |
|---|---|---|
| Gravador validado contra o roteador | OLMoE 788/788 posições; Qwen3-30B 774/774 | `docs/data/traces/validacao/` |
| Trace principal | Qwen3-30B-A3B-Instruct-2507 Q3_K_S: 200 prompts, 51.110 tokens de geração, 48 camadas × top-8 de 128 | `docs/data/traces/manifesto.json` |
| Q3_K_S representa o Q4_K_M? | Experts coincidem em 93,6 % (por camada: 92,1 % a 95,3 %; 20 prompts, 1.111 posições) | `docs/data/traces/sobreposicao-q3ks-q4km.json` |
| NVMe com Experts do Qwen | ~3.400 MB/s com 8 leituras em paralelo (QD8) | `docs/data/disco/2026-12-11-nvme-qwen3-30b-q3ks.json` |
| SATA | ~231 MB/s (medido com Experts do OLMoE) | `docs/data/disco/2026-12-09-sata-olmoe.json` |
| HD | 100 MB/s, **valor suposto** | — |
| Cálculo, Qwen3-30B Q3_K_S, CPU | 157,7 ms/token, **limite superior** (inclui leituras do disco) | `docs/data/calculo/2026-12-11-qwen3-30b-q3ks.json` |
| llama.cpp com mmap, Q4_K_M | 282,6 ms/token | `docs/data/calculo/2026-12-11-qwen3-30b-q4km-mmap.json` |

Pela regra combinada (sobreposição ≥ 90 %), o critério foi medido no Q3_K_S.

## 2. Resultado principal: NVMe, cálculo medido

Ganho no tempo por token em relação ao LRU no mesmo orçamento: média das 5 partes, cada uma comparada com o LRU da mesma parte. A variação entre as partes ficou abaixo de 1 ponto. Fonte: `docs/data/simulacoes/qwen3-30b-q3ks-nvme.csv`.

| Orçamento p/ Experts | LRU (ms/token) | Melhor grafo | Belady (teto) | Oráculo (teto) | Bytes do grafo vs LRU | Leitura escondida |
|---|---:|---:|---:|---:|---:|---:|
| 5 % (0,6 GB) | 386 | **+21 %** | +34 % | +41 % | 32 % a mais | 35 % |
| 10 % (1,2 GB) | 264 | **+13 %** | +18 % | +38 % | 67 % a mais | 41 % |
| 20 % (2,5 GB) | 215 | +7 % | +15 % | +26 % | 63 % a mais | 40 % |
| 30 % (3,7 GB) | 188 | +3 % | +10 % | +16 % | 59 % a mais | 36 % |
| 50 % (6,2 GB) | 165 | 0 % | +3 % | +4 % | 62 % a mais | 26 % |

- **Melhor grafo:** camada L → L+1, 8 Experts pré-carregados por camada, pesos normalizados.
- **Belady:** cache ideal que conhece o futuro, sem pré-carga.
- **Oráculo:** pré-carga perfeita.
- Com 5 % de orçamento, o LRU acerta 0 %: o conjunto de um token (48 × 8 Experts) não cabe no cache. É o mesmo efeito do kimi-k3-in-c.

## 3. Sensibilidade

Ganho no tempo por token do melhor grafo em relação ao LRU. Fonte: os CSVs `qwen3-30b-q3ks-*.csv` e `relatorio/criterio.json`.

| Cenário | 5 % | 10 % | 20 % | 30 % | Critério da Fase 1 |
|---|---:|---:|---:|---:|---|
| NVMe, principal | +21 % | +13 % | +7 % | +3 % | passa |
| NVMe, cálculo 2× mais lento | +19 % | +8 % | +3 % | +1 % | passa |
| NVMe, cálculo 2× mais rápido | +14 % | +8 % | +5 % | +2 % | não passa |
| NVMe, cálculo 4× mais rápido | +6 % | −1 % | +2 % | 0 % | não passa |
| NVMe, Experts contíguos | +18 % | +11 % | +5 % | +2 % | passa |
| NVMe, cache zerado por prompt | +18 % | +11 % | +5 % | +2 % | passa |
| NVMe, área de pré-carga de 5 % | +18 % | +13 % | +8 % | +5 % | passa |
| SATA | 0 % | −10 % | −7 % | −7 % | não passa |
| HD (suposição) | −2 % | −15 % | −13 % | −13 % | não passa |

No SATA e no HD, o Belady sozinho ganharia de +40 % a +55 %.

## 4. O critério, ao pé da letra

- **≥ 20 % menos bytes por token:** não passa em nenhum cenário. O grafo sempre lê mais que o LRU.
- **≥ 30 % da leitura escondida, com margem acima de 2σ:** passa no NVMe com o cálculo medido e nas variantes, e não passa com cálculo mais rápido, nem no SATA ou no HD.

**Veredito:** passa só no NVMe, pelo tempo escondido, com um ganho real de velocidade modesto. Os dados não sustentam a pré-carga pelo grafo como peça central do motor.

## 5. O que os dados apontam

1. O "tempo escondido" exagera o ganho: esconder 35–41 % da leitura vira só 7–21 % de velocidade, porque o grafo aumenta a leitura total.
2. O ganho depende de duas coisas ao mesmo tempo: pouca memória para Experts (≤ 20 %) e cálculo lento o bastante para esconder a leitura.
3. Em disco lento, as pré-cargas erradas disputam o disco, que já é o gargalo.
4. O Belady ganha do grafo em todos os cenários. Uma política de cache realizável que chegue perto dele vale mais que a pré-carga.
5. Perfil por tarefa, ligações entre tokens, saltos de 2 camadas e mais Experts por camada não melhoraram o grafo simples L → L+1.

## 6. Limitações

- O cálculo de 157,7 ms/token é um limite superior. A Fase 1.5 mede o cálculo sem disco.
- O SATA foi medido com Experts do OLMoE, e o HD é suposto.
- Só o Qwen3-30B entra no critério. O OLMoE e o Qwen3.6-35B não foram gravados por completo, e o teste a temperatura 0,7 não foi feito.
- O simulador não foi calibrado contra uma execução real. A Fase 1.5 faz essa calibração com o mmap do llama.cpp.
- O Smart App Control bloqueou o llama.cpp com Vulkan, inclusive compilado aqui. Tudo foi medido em CPU.

## 7. Próximo passo e base da Fase 2

- **Próximo passo:** a Fase 1.5 testa no simulador políticas de **cache** realizáveis, entre elas o grafo decidindo o descarte. A Fase 2 só é especificada depois dela.
- **Base da Fase 2 (proposta, não decidida):** um fork do llama.cpp. Os kernels do kimi-k3-in-c servem só para a arquitetura do Kimi K3 (MLA, MXFP4, safetensors), enquanto os modelos-alvo usam GGUF com quantizações K, que o llama.cpp já executa. Do kimi-k3-in-c fica o desenho de leitura: lote ordenado por posição no disco, tronco fixo e anel para a camada L+1. A decisão fica para o ADR da Fase 1.5.

---

# Resultados da Fase 1.5

**Pergunta:** uma política de cache realizável, com ou sem o Grafo de ligações, ganha do LRU o bastante para ser a base do motor?

**Resposta curta: não.** Nenhuma das 19 políticas testadas passa no critério fixado em `docs/PLANO-fase-1-5.md`. Só o orçamento de 5 % chega aos 15 % de ganho no NVMe, e o critério pede dois. O passado já entrega quase tudo o que dá para prever; o que falta para o Belady vem de conhecer o futuro. O maior ganho estimado veio de outro lugar: **o jeito de ler o disco**, e só com modelos muito maiores que a RAM.

Comando do relatório e números completos: `docs/data/simulacoes/fase-1-5/relatorio/`. Traces: `docs/data/traces/manifesto.json`.

## 1. Critério

O modelo é o Qwen3-30B-A3B Q3_K_S, com 5 partes por prompt e cálculo de 131,1 ms/token.

| Política | (a) orçamentos ≥ 15 % no NVMe | (b) SATA nos mesmos | (c) pior ganho | (d) ≥ metade do Belady | Passa |
|---|---|---|---:|---|---|
| `lfu-decay:tune` | 5 % | sim | 0,1 % | sim | **não** |
| `arc` | nenhum | não | −0,1 % | não | **não** |
| `per-layer:fixed:lru` | 5 % | sim | −21,9 % | sim | **não** |
| `per-layer:fixed:lfu` | 5 % | sim | −12,7 % | sim | **não** |
| `cycle` | 5 % | sim | −9,0 % | sim | **não** |
| `graph-evict:tune` | 5 % | sim | −39,4 % | sim | **não** |
| `graph-cycle:tune` | 5 % | sim | −39,2 % | sim | **não** |
| `per-layer:prop:lru` | 5 % | sim | −1,5 % | sim | **não** |
| `per-layer:prop:lfu` | 5 % | sim | 0,1 % | sim | **não** |
| `preload:k2:queued` | 5 % | sim | −6,4 % | sim | **não** |
| `preload:k4:queued` | 5 % | sim | −12,4 % | sim | **não** |
| `preload:t0.3:queued` | 5 % | sim | −3,3 % | sim | **não** |
| `preload:t0.5:queued` | 5 % | sim | 0,1 % | sim | **não** |
| `preload:t0.7:queued` | 5 % | sim | 0,1 % | sim | **não** |
| `preload:k2` | 5 % | sim | −3,7 % | sim | **não** |
| `preload:k4` | 5 % | sim | −6,8 % | sim | **não** |
| `preload:t0.3` | 5 % | sim | −1,8 % | sim | **não** |
| `preload:t0.5` | 5 % | sim | 0,1 % | sim | **não** |
| `preload:t0.7` | 5 % | sim | 0,1 % | sim | **não** |

- **(c) nas linhas `preload`:** foi medido só com o cálculo ×1. Os cálculos ×0,5 e ×2 não foram simulados para elas, porque todas já falham em (a).
- **Escolha otimista:** os limites θ e K da pré-carga foram comparados nos próprios prompts de teste. Mesmo com essa vantagem, nenhum passa.
- **Cálculo de 81,5 ms:** com o valor mais baixo que os dados admitem, as políticas de cache também não passam (`relatorio-calculo-81ms/`).

## 2. Ganho de tempo sobre o LRU, em %

Média das 5 partes. Os desvios e os cálculos ×0,5 e ×2 estão em `relatorio/politicas.csv`.

**NVMe**

| Política | 5 % | 10 % | 15 % | 20 % | 30 % | 40 % | 50 % |
|---|---:|---:|---:|---:|---:|---:|---:|
| `lfu-decay:tune` | 25,4 | 3,0 | 2,1 | 2,1 | 1,6 | 0,5 | 0,2 |
| `arc` | 0,0 | 0,8 | 0,3 | −0,0 | 0,4 | 0,1 | 0,0 |
| `per-layer:fixed:lru` | 25,1 | 2,5 | 1,9 | 0,3 | −0,9 | −1,6 | −1,4 |
| `per-layer:fixed:lfu` | 25,1 | 5,1 | 4,5 | 2,8 | 1,0 | −0,4 | −0,8 |
| `cycle` | 25,7 | 2,7 | 1,2 | 1,0 | 0,5 | −0,3 | −0,6 |
| `graph-evict:tune` | 23,4 | 2,4 | 0,8 | −0,4 | −2,1 | −2,8 | −2,6 |
| `graph-cycle:tune` | 24,1 | 2,9 | 1,0 | −0,2 | −2,0 | −2,8 | −2,6 |
| `per-layer:prop:lru` | 25,9 | 3,6 | 2,1 | 1,4 | 0,4 | −0,1 | −0,1 |
| `per-layer:prop:lfu` | 26,1 | 5,4 | 4,4 | 3,8 | 2,1 | 0,7 | 0,1 |
| `preload:k2:queued` | 26,6 | 5,7 | 4,1 | 3,3 | 1,6 | 0,5 | 0,1 |
| `preload:k4:queued` | 27,2 | 7,1 | 5,0 | 3,8 | 1,7 | 0,5 | 0,1 |
| `preload:t0.3:queued` | 26,4 | 5,4 | 4,1 | 3,3 | 1,7 | 0,5 | 0,1 |
| `preload:t0.5:queued` | 26,1 | 5,4 | 4,4 | 3,8 | 2,0 | 0,7 | 0,1 |
| `preload:t0.7:queued` | 26,1 | 5,4 | 4,4 | 3,8 | 2,1 | 0,7 | 0,1 |
| `preload:k2` | 26,1 | 5,3 | 4,3 | 3,7 | 1,8 | 0,5 | 0,1 |
| `preload:k4` | 26,1 | 5,3 | 4,2 | 3,6 | 1,8 | 0,5 | 0,1 |
| `preload:t0.3` | 26,1 | 5,3 | 4,3 | 3,7 | 1,9 | 0,6 | 0,1 |
| `preload:t0.5` | 26,1 | 5,4 | 4,4 | 3,8 | 2,1 | 0,7 | 0,1 |
| `preload:t0.7` | 26,1 | 5,4 | 4,4 | 3,8 | 2,1 | 0,7 | 0,1 |

**SATA**

| Política | 5 % | 10 % | 15 % | 20 % | 30 % | 40 % | 50 % |
|---|---:|---:|---:|---:|---:|---:|---:|
| `lfu-decay:tune` | 38,3 | 6,1 | 5,1 | 5,8 | 6,4 | 3,1 | 1,2 |
| `arc` | 0,0 | 1,7 | 0,6 | −0,1 | 1,4 | 0,6 | 0,1 |
| `per-layer:fixed:lru` | 37,8 | 5,2 | 4,4 | 0,8 | −3,8 | −9,0 | −11,5 |
| `per-layer:fixed:lfu` | 37,8 | 10,5 | 10,7 | 7,8 | 3,8 | −2,4 | −6,6 |
| `cycle` | 38,7 | 5,5 | 2,9 | 2,7 | 2,0 | −1,7 | −4,7 |
| `graph-evict:tune` | 35,3 | 4,9 | 1,8 | −1,1 | −8,2 | −16,3 | −20,6 |
| `graph-cycle:tune` | 36,3 | 6,0 | 2,5 | −0,7 | −8,0 | −16,2 | −20,5 |
| `per-layer:prop:lru` | 39,0 | 7,3 | 5,0 | 3,9 | 1,6 | −0,4 | −0,8 |
| `per-layer:prop:lfu` | 39,3 | 11,0 | 10,5 | 10,7 | 8,1 | 3,9 | 1,1 |
| `preload:k2:queued` | 34,4 | 4,1 | 3,8 | 3,7 | 1,0 | −1,7 | −2,0 |
| `preload:k4:queued` | 29,0 | −2,0 | −0,9 | −0,6 | −3,0 | −5,1 | −4,2 |
| `preload:t0.3:queued` | 35,8 | 6,3 | 5,8 | 5,7 | 3,2 | 0,2 | −0,8 |
| `preload:t0.5:queued` | 39,2 | 10,9 | 10,4 | 10,6 | 8,0 | 3,8 | 1,0 |
| `preload:t0.7:queued` | 39,3 | 11,0 | 10,5 | 10,7 | 8,1 | 3,9 | 1,1 |
| `preload:k2` | 39,3 | 10,5 | 9,6 | 9,1 | 5,3 | 0,8 | −1,0 |
| `preload:k4` | 39,3 | 10,0 | 8,8 | 8,0 | 3,7 | −0,9 | −2,3 |
| `preload:t0.3` | 39,3 | 10,5 | 9,7 | 9,3 | 5,9 | 1,7 | −0,2 |
| `preload:t0.5` | 39,3 | 11,0 | 10,5 | 10,6 | 8,1 | 3,9 | 1,1 |
| `preload:t0.7` | 39,3 | 11,0 | 10,5 | 10,7 | 8,1 | 3,9 | 1,1 |

**HD (100 MB/s, valor suposto)**

| Política | 5 % | 10 % | 15 % | 20 % | 30 % | 40 % | 50 % |
|---|---:|---:|---:|---:|---:|---:|---:|
| `lfu-decay:tune` | 39,3 | 6,4 | 5,4 | 6,4 | 7,6 | 4,1 | 1,9 |
| `arc` | 0,0 | 1,8 | 0,7 | −0,1 | 1,7 | 0,8 | 0,1 |
| `per-layer:fixed:lru` | 38,8 | 5,5 | 4,8 | 0,9 | −4,5 | −12,0 | −18,1 |
| `per-layer:fixed:lfu` | 38,8 | 11,1 | 11,5 | 8,6 | 4,5 | −3,2 | −10,5 |
| `cycle` | 39,8 | 5,8 | 3,1 | 3,0 | 2,3 | −2,3 | −7,4 |
| `graph-evict:tune` | 36,2 | 5,2 | 2,0 | −1,2 | −9,8 | −21,7 | −32,5 |
| `graph-cycle:tune` | 37,3 | 6,3 | 2,7 | −0,7 | −9,5 | −21,6 | −32,4 |
| `per-layer:prop:lru` | 40,1 | 7,7 | 5,4 | 4,3 | 1,9 | −0,5 | −1,2 |
| `per-layer:prop:lfu` | 40,3 | 11,6 | 11,3 | 11,8 | 9,6 | 5,2 | 1,7 |
| `preload:k2:queued` | 33,7 | 1,9 | 1,7 | 1,5 | −2,0 | −5,9 | −6,4 |
| `preload:k4:queued` | 27,4 | −6,1 | −5,1 | −5,1 | −8,8 | −12,4 | −11,6 |
| `preload:t0.3:queued` | 35,8 | 5,2 | 4,8 | 4,5 | 1,6 | −2,1 | −3,3 |
| `preload:t0.5:queued` | 40,3 | 11,5 | 11,2 | 11,6 | 9,5 | 5,1 | 1,6 |
| `preload:t0.7:queued` | 40,3 | 11,6 | 11,3 | 11,8 | 9,6 | 5,2 | 1,7 |
| `preload:k2` | 40,3 | 10,9 | 10,0 | 9,5 | 5,0 | −0,8 | −3,7 |
| `preload:k4` | 40,3 | 10,4 | 9,1 | 8,1 | 2,6 | −3,9 | −6,8 |
| `preload:t0.3` | 40,3 | 11,0 | 10,2 | 9,9 | 6,1 | 0,9 | −1,8 |
| `preload:t0.5` | 40,3 | 11,6 | 11,3 | 11,7 | 9,6 | 5,2 | 1,6 |
| `preload:t0.7` | 40,3 | 11,6 | 11,3 | 11,8 | 9,6 | 5,2 | 1,7 |

- **Melhor cache: `per-layer:prop:lfu`.** Divide a memória entre as camadas conforme a necessidade de cada uma e descarta o Expert menos usado, com decaimento. Nunca ficou atrás do LRU nos 63 cenários do critério.
- **O grafo decidindo o descarte (`graph-evict`, a hipótese principal) perde do LRU** a partir de 20 % de orçamento no NVMe.
- **A pré-carga com confiança soma no máximo 1,7 ponto** à melhor cache no NVMe. No SATA e no HD, ela empata quando quase não age e piora quando age mais.
- **O grafo da Fase 1, sem filtro de confiança, ganhava mais no NVMe:** 13 % com 10 % de orçamento e 7 % com 20 % (8 Experts por camada, cálculo de 157,7 ms). Ele também não passaria aqui: perde até 10 % no SATA, e (c) aceita no máximo 2 %. Essa versão agressiva não foi testada sobre a cache nova.

## 3. Quanto do caminho LRU → Belady cada política percorre

Fração do tempo por token no NVMe (1 = Belady).

| Política | 5 % | 10 % | 15 % | 20 % | 30 % | 40 % | 50 % |
|---|---:|---:|---:|---:|---:|---:|---:|
| `lfu-decay:tune` | 0,69 | 0,15 | 0,11 | 0,12 | 0,14 | 0,08 | 0,05 |
| `arc` | 0,00 | 0,04 | 0,01 | −0,00 | 0,03 | 0,02 | 0,00 |
| `per-layer:fixed:lru` | 0,68 | 0,12 | 0,10 | 0,02 | −0,08 | −0,24 | −0,43 |
| `per-layer:fixed:lfu` | 0,68 | 0,25 | 0,24 | 0,17 | 0,09 | −0,07 | −0,25 |
| `cycle` | 0,70 | 0,13 | 0,06 | 0,06 | 0,04 | −0,05 | −0,18 |
| `graph-evict:tune` | 0,64 | 0,12 | 0,04 | −0,02 | −0,19 | −0,44 | −0,78 |
| `graph-cycle:tune` | 0,66 | 0,14 | 0,06 | −0,01 | −0,18 | −0,44 | −0,78 |
| `per-layer:prop:lru` | 0,71 | 0,17 | 0,11 | 0,08 | 0,04 | −0,01 | −0,03 |
| `per-layer:prop:lfu` | 0,71 | 0,26 | 0,24 | 0,23 | 0,18 | 0,11 | 0,04 |
| `preload:k2:queued` | 0,72 | 0,28 | 0,22 | 0,20 | 0,14 | 0,07 | 0,02 |
| `preload:k4:queued` | 0,74 | 0,35 | 0,27 | 0,23 | 0,15 | 0,08 | 0,03 |
| `preload:t0.3:queued` | 0,72 | 0,27 | 0,22 | 0,20 | 0,15 | 0,08 | 0,03 |
| `preload:t0.5:queued` | 0,71 | 0,26 | 0,24 | 0,23 | 0,18 | 0,11 | 0,04 |
| `preload:t0.7:queued` | 0,71 | 0,26 | 0,24 | 0,23 | 0,18 | 0,11 | 0,04 |
| `preload:k2` | 0,71 | 0,26 | 0,23 | 0,22 | 0,16 | 0,08 | 0,03 |
| `preload:k4` | 0,71 | 0,26 | 0,23 | 0,22 | 0,16 | 0,08 | 0,02 |
| `preload:t0.3` | 0,71 | 0,26 | 0,23 | 0,22 | 0,17 | 0,09 | 0,03 |
| `preload:t0.5` | 0,71 | 0,26 | 0,24 | 0,23 | 0,18 | 0,11 | 0,04 |
| `preload:t0.7` | 0,71 | 0,26 | 0,24 | 0,23 | 0,18 | 0,11 | 0,04 |

## 4. Quanto cada fonte prevê

Acerto, em %, dos 8 Experts do próximo token, em todas as camadas. Fonte: `previsibilidade.json`.

| Fonte | Parte 1 | 2 | 3 | 4 | 5 | Média ± σ |
|---|---:|---:|---:|---:|---:|---:|
| Repetir os do token anterior | 46,1 | 47,1 | 47,2 | 46,9 | 47,7 | **47,0 ± 0,6** |
| Frequência no treino | 19,9 | 19,7 | 21,8 | 18,8 | 21,3 | **20,3 ± 1,2** |
| Grafo, entre tokens | 40,5 | 41,1 | 42,9 | 40,3 | 43,0 | **41,5 ± 1,3** |
| Grafo, entre camadas | 49,6 | 49,9 | 51,4 | 49,1 | 51,6 | **50,3 ± 1,1** |
| Grafo, os dois | 48,7 | 49,1 | 50,7 | 48,2 | 50,9 | **49,5 ± 1,2** |
| Grafo + token anterior (peso 0,1) | 52,3 | 53,0 | 53,9 | 52,4 | 54,0 | **53,1 ± 0,8** |
| Grafo + token anterior (peso 0,3) | 46,8 | 47,8 | 48,0 | 47,6 | 48,4 | **47,7 ± 0,6** |
| Frequência + token anterior (peso 0,1) | 32,6 | 32,6 | 35,3 | 31,0 | 35,3 | **33,4 ± 1,9** |
| Frequência + token anterior (peso 0,3) | 44,6 | 45,6 | 45,9 | 45,3 | 46,2 | **45,5 ± 0,6** |

A melhor combinação acerta pouco mais da metade. Repetir o token anterior, que é o que uma cache já faz de graça, chega a 47 %. Por isso sobra pouco para o grafo acrescentar.

## 5. Outros modelos

Ganho de tempo sobre o LRU no NVMe, em %, sem pré-carga.

| Modelo e política | 5 % | 10 % | 15 % | 20 % | 30 % | 40 % | 50 % |
|---|---:|---:|---:|---:|---:|---:|---:|
| OLMoE, `lfu-decay:tune` | 16,6 | 27,3 | 3,8 | 7,8 | 4,8 | 4,5 | 4,2 |
| OLMoE, `per-layer:fixed:lfu` | 16,3 | 27,1 | 5,4 | 11,1 | 10,6 | 8,0 | 7,1 |
| OLMoE, `per-layer:prop:lfu` | 16,8 | 28,3 | 7,6 | 11,7 | 8,6 | 9,5 | 7,8 |
| OLMoE, `belady` (teto) | 25,4 | 41,8 | 27,4 | 32,6 | 31,9 | 30,1 | 26,3 |
| Qwen3.6-35B, `lfu-decay:tune` | 2,2 | 1,3 | 2,1 | 1,3 | 0,2 | 0,2 | 0,0 |
| Qwen3.6-35B, `per-layer:fixed:lfu` | 4,6 | 2,5 | 1,9 | 1,1 | −1,3 | −2,5 | −2,6 |
| Qwen3.6-35B, `per-layer:prop:lfu` | 4,9 | 2,9 | 2,4 | 2,0 | 0,7 | 0,2 | 0,2 |
| Qwen3.6-35B, `belady` (teto) | 18,4 | 17,2 | 16,0 | 14,4 | 10,0 | 6,5 | 3,9 |

A mesma cache vai de um ganho alto no OLMoE a quase nada no Qwen3.6-35B. O cálculo do Qwen3.6-35B (111,2 ms) é estimado a partir do OLMoE, não medido. O último bloco desse modelo é um cabeçote de previsão multi-token, que a decodificação comum não roda, e ficou de fora.

## 6. Cálculo limpo e calibração

| Item | Valor | Fonte |
|---|---|---|
| OLMoE Q8_0, todo na RAM | 63,8 ms/token (4 MB lidos na geração) | `docs/data/calculo/2027-01-01-olmoe-q8-limpo.json` |
| Qwen3-30B Q3_K_S, escalado por bytes ativos | 81,5 ms/token | `2027-01-01-escala-limpo.json` |
| Qwen3-30B Q3_K_S, medido menos a leitura | **131,1 ms/token**, usado no critério | `2027-01-01-calculo-calibrado.json` |

- **Ajuste do modelo de custo:** a escala por bytes erra mais de 25 %, o limite do plano. O cálculo passou a ser o tempo medido menos o tempo de leitura por falta de página. Ele pode incluir parte do custo do próprio mmap, então um leitor próprio ficaria entre 81,5 e 131 ms.
- **Simulador contra a execução de hoje (Q4_K_M):** 195,7 ms simulados contra 185,5 ms medidos, **+5,5 %**, com 9,0 GB de cache de páginas. O cálculo do Q4_K_M usado ali vem do Q3_K_S, não da própria medição.
- **Os 282,6 ms de 11/12/2026 não se repetiram.** Hoje o mesmo modelo deu 185,5 e 196,8 ms. O simulador calibrado fica 32 % a 39 % abaixo de 282,6, e cerca de 95 ms seguem sem explicação.
- **Qual explicação pesa mais: o cálculo.** Dos 185,5 ms, cerca de 161 são cálculo e 25 são leitura. O Q4_K_M custa de 1,23 a 1,32 vez o cálculo do Q3_K_S, perto da proporção de tamanho (1,24).
- **GPU:** sem medida. O Smart App Control bloqueou o llama.cpp com Vulkan na Fase 1, e ele não foi contornado.

## 7. Exploratório: leitura direta contra mmap

Mesmo Trace e mesmo LRU; só muda o jeito de ler. O mmap é o medido com 6 processos (1.158 MB/s). A leitura direta foi medida com o padrão de um motor, um lote ordenado por camada (2.020 a 2.535 MB/s, `docs/data/disco/2027-01-01-nvme-replay-qwen3-30b-q3ks.json`).

| Orçamento | mmap (ms/token) | Direta (ms/token) | Economia, NVMe | Direta + melhor cache, NVMe | Economia, SATA | Economia, NVMe, cálculo de 81,5 ms |
|---|---:|---:|---:|---:|---:|---:|
| 5 % | 804 | 438 | **45,5 %** | 61,1 % | 16,3 % | 48,5 % |
| 10 % | 443 | 278 | **37,2 %** | 41,2 % | 15,7 % | 41,9 % |
| 15 % | 357 | 240 | **32,8 %** | 36,4 % | 15,3 % | 38,1 % |
| 20 % | 299 | 215 | **28,2 %** | 31,7 % | 14,8 % | 33,8 % |
| 30 % | 221 | 180 | **18,8 %** | 21,2 % | 13,3 % | 24,2 % |
| 40 % | 175 | 156 | **11,1 %** | 12,1 % | 10,9 % | 15,5 % |
| 50 % | 152 | 143 | **5,9 %** | 6,1 % | 7,7 % | 8,7 % |

- A meta exploratória de 30 % é atingida no NVMe com **orçamentos de até 15 %**. Com 20 % fica perto, e de 30 % para cima não chega. No SATA não é atingida.
- **Neste PC, com o Qwen3-30B, o ganho seria pequeno.** Sobram cerca de 9 GB para o modelo, e a leitura é só 25 dos 185 ms por token. Nem uma leitura instantânea ganharia mais de uns 13 %.
- O ganho alto exige Experts que ocupem bem mais que a RAM. Supondo 7 GB livres para eles, 15 % de orçamento significa uns 47 GB de Experts.
- Estes são tempos simulados com bandas medidas. Nenhum leitor próprio rodou dentro do llama.cpp ainda.

## 8. Recomendação para a Fase 2

1. **Não construir o motor em torno de previsão.** O Grafo de ligações e a pré-carga de Experts saem do desenho inicial. A pré-carga agressiva pode voltar como opção só para NVMe com pouca memória, se for medida sobre o leitor novo.
2. **Candidata principal: um leitor próprio de Experts para o llama.cpp**, com leitura direta em lotes ordenados e a cache `per-layer:prop:lfu`.
3. **Antes do motor, um protótipo com regra de parada.** Ele mede o ganho real contra o mmap num modelo cujos Experts passem muito da RAM. A Fase 2 só segue se a economia estimada aparecer.
4. **Decidir o alvo primeiro.** Para modelos como o Qwen3-30B neste PC, o gargalo é o cálculo, e um leitor novo quase não muda nada. O leitor só se justifica se a meta for rodar modelos bem maiores.

## 9. Desvios e limitações

- **Política 4, desvio aprovado em 14/12/2026:** o intervalo estimado entre usos nunca fica menor que o tempo já passado desde o último uso. Sem isso, um Expert parado há muito tempo guardava um intervalo curto e velho e nunca saía da memória.
- **Pré-carga com duas regras:** a do plano, que não pré-carrega quando o passo teve leitura por demanda, quase nunca age com pouca memória. Por isso foi testada também uma variante que põe a pré-carga na fila depois da demanda (`:queued`).
- **Divisão proporcional refeita:** a primeira versão tirava memória demais das camadas com Experts maiores. As linhas `per-layer:prop` de `qwen3-30b-q3ks-parte2.csv` têm esse defeito; valem as de `qwen3-30b-q3ks-parte2-prop.csv`.
- O HD é suposto. O teste a temperatura 0,7 não foi feito.
- Os cálculos foram medidos com o plano de energia "Economia de energia" do Windows.
