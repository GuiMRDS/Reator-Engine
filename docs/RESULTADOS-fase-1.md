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
