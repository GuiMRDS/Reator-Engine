# Plano da Fase 1.5 — o que fica na memória

Aprovado pelo usuário em 14/12/2026, antes de qualquer código. O critério abaixo está fixo e não muda depois dos dados.

**Hipótese:** o maior espaço está em decidir o que fica na memória, não em adivinhar o que buscar (`docs/RESULTADOS-fase-1.md`, ADR 0001).

**Escopo:** só o simulador. Os traces são os já gravados, mais o OLMoE e o Qwen3.6-35B da Parte 4. Nada de motor, nada de C, nenhum trace novo do Qwen3-30B.

## Regras

- Branch `exp/fase-1-5`, PRs pequenos e empilhados, sem merge.
- Validação cruzada em 5 partes, separadas por prompt. Comandos e resultados em `docs/data/`.
- **Toda política é realizável:** usa só o passado e o presente do trace. Um teste troca o futuro do trace depois do token t e exige decisões idênticas até t. Belady e Oráculo aparecem só como tetos.
- Hiperparâmetros (meia-vida, partição, peso da frequência, limite θ) são escolhidos simulando os prompts de **treino** de cada parte e medidos nos prompts de teste dessa parte.

## Decisões

| # | Decisão |
|---|---|
| 1 | O RESULTADOS e o ADR da Fase 1 são escritos primeiro, a partir da conclusão do usuário. |
| 2 | Parte 4: gravar o OLMoE com 200 prompts e o Qwen3.6-35B Q4_K_M com 100 prompts (20 por tipo), respeitando o limite de 9 GB de RAM livre. |
| 3 | GPU: registrar que o llama.cpp com Vulkan compilado localmente já foi bloqueado pelo Smart App Control na Fase 1, e seguir na CPU. Nenhuma nova tentativa; o Smart App Control nunca é desligado. |
| 4 | Leitura do critério: a margem de 2σ é um limite inferior (média − 2σ ≥ meta); "todos os cenários" = discos × orçamentos × cálculo ×0,5/×1/×2; a fração LRU→Belady é medida em tempo por token. |
| 5 | SATA medido de novo com o tamanho dos Experts do Qwen, num arquivo temporário de 4 GB no C:, apagado no fim. |

## Parte 1 — simulador confiável

1. **Cálculo limpo (CPU).**
   - Medir o OLMoE Q8_0 inteiro na RAM, com `--mlock`. Se o Windows recusar, valem só execuções que leram menos de 50 MB do disco.
   - Escalar para o Qwen3-30B por **bytes ativos por token** (escala principal: o decode na CPU é limitado pela banda da memória) e por **parâmetros ativos** (sensibilidade). As duas contas ficam registradas.
   - O Q3_K_S não cabe na RAM livre e o llama.cpp não fixa só parte das camadas. Os 157,7 ms medidos ficam como limite superior do valor escalado.
2. **GPU:** decisão 3.
3. **Calibração.**
   - Modo `--mmap` do simulador: o arquivo inteiro (tronco + Experts) passa por um cache aproximadamente LRU, com orçamento igual à RAM livre registrada na medição. Sem pré-carga; leituras por falta de página, na banda do NVMe com 1 leitura por vez.
   - Rodar sobre o trace Q4_K_M de 20 prompts e comparar com os **282,6 ms/token** medidos, e os bytes por token com a leitura medida.
   - Se a diferença passar de 25 %, ajustar o modelo de custo e explicar o ajuste antes de seguir.
4. **SATA:** decisão 5.

## Parte 2 — políticas de cache, sem pré-carga

Base: LRU. Teto: Belady. O Expert da camada que está rodando nunca é descartado durante o seu próprio passo.

Notação: `d(j)` = passos até a camada j rodar de novo (1..L).

```text
1. LFU com decaimento (H em tokens, escolhido no treino entre 8, 32, 128)
   uso de k:  c[k] = c[k]·2^(−(agora − último[k])/(H·L)) + 1
   descarte:  menor c[k] decaído

2. ARC (Megiddo–Modha), contado em Experts
   T1 = visto 1 vez, T2 = visto ≥ 2 vezes; listas fantasma B1, B2; alvo p adaptativo
   descarte:  LRU de T1 se |T1| > p, senão LRU de T2

3. Cache por camada: orçamento_j = B/L (fixo) ou proporcional à curva de faltas da camada no treino
   descarte:  LRU ou LFU com decaimento dentro da camada j

4. Consciente do ciclo de camadas (Belady prático)
   intervalo[k] = média móvel de tokens entre usos de k (sem histórico: 1/frequência_treino[k])
   próximo(k)   = d(camada de k) + L·(intervalo[k] − 1)
   descarte:    maior próximo(k)

5. Grafo decidindo o descarte (hipótese principal; não lê nenhum byte a mais)
   depois que a camada l escolhe S no token t:
     p_l     = média_{a∈S} P(e em l, t+1 | a em l, t)                         (ligação entre tokens)
     p_{l+1} = ½·[média_{a∈S} P(e em l+1 | a em l) + previsão por token de l+1] (ligação entre camadas)
     p = (1 − w)·previsão + w·frequência_treino, com w escolhido no treino entre 0,1, 0,2 e 0,4
   descarte:  menor p[k] (probabilidade de uso na próxima vez que a camada dele rodar)

6. Combinação 4 + 5
   próximo(k) = d(camada de k) + L·(1/p[k] − 1)
   descarte:  maior próximo(k)
```

## Parte 3 — pré-carga com confiança (sobre a melhor política da Parte 2)

```text
depois da camada l: p_{l+1} como na política 5
candidatos = {e : p_{l+1}[e] ≥ θ}, θ ∈ {0,3; 0,5; 0,7}   — ou os K mais prováveis, K ∈ {2, 4}
se há leituras por demanda esperando no disco: não pré-carrega nada neste passo
senão: enfileira os candidatos fora da memória (prazo = próxima execução de l+1)
```

Medido no NVMe, no SATA e no HD.

## Parte 4 — outros modelos

As 2 ou 3 melhores políticas, mais o LRU e o Belady, no OLMoE e no Qwen3.6-35B (decisão 2).

## Varreduras

- Qwen3-30B Q3_K_S.
- Orçamentos de 5, 10, 15, 20, 30, 40 e 50 %.
- NVMe (medido), SATA (medido de novo) e HD a 100 MB/s (suposição).
- Cálculo limpo × {0,5; 1; 2}.
- 5 partes.

## Critério (fixo)

O modelo é o Qwen3-30B-A3B, com o cálculo limpo da Parte 1 e o simulador calibrado. Em cada orçamento, a **melhor política realizável** (cache, com ou sem pré-carga) é comparada com o LRU do mesmo orçamento.

- Ganho = 1 − t_política / t_LRU, pareado por parte.
- Média ± σ sobre as 5 partes.
- **Uma única política** precisa cumprir todas as condições abaixo.

| # | Condição | Medida |
|---|---|---|
| a | NVMe | ganho ≥ **15 %** com média − 2σ ≥ 15 %, em **≥ 2 orçamentos** entre {5, 10, 15, 20, 30} |
| b | SATA | ganho ≥ **10 %** com média − 2σ ≥ 10 %, **nos mesmos orçamentos** que passam em (a) |
| c | Nunca pior | ganho médio ≥ **−2 %** em **todos** os cenários: NVMe/SATA/HD × 7 orçamentos × cálculo ×0,5/×1/×2 |
| d | Distância LRU→Belady | (t_LRU − t_política)/(t_LRU − t_Belady) ≥ **0,5**, no NVMe, nos orçamentos que passam em (a) |
| e | Margem | incluída em (a) e (b): o limite inferior média − 2σ precisa cumprir a meta |

**Se passar**, a política é a base da Fase 2. **Se não passar**, o relatório diz para onde os dados apontam (por exemplo quantização mais agressiva dos Experts raros, ou decodificação especulativa) antes de qualquer motor.

## Mudanças decididas depois

| Data | Decisão |
|---|---|
| 14/12/2026 | **Política 4, desvio aprovado:** o intervalo estimado entre usos de um Expert nunca fica menor que o tempo já passado desde o seu último uso. Sem isso, um Expert parado há muito tempo guarda um intervalo curto e velho e nunca é descartado. A ideia da política não muda. |
| 14/12/2026 | **Tabela "quanto cada fonte prevê"** no RESULTADOS: acerto dos 8 Experts do próximo token por repetição do token anterior, grafo (entre tokens, entre camadas e os dois), frequência e combinações, em cada uma das 5 partes. |
| 14/12/2026 | **Hipótese exploratória, fora do critério** (o critério acima não muda): o gargalo do llama.cpp com modelo maior que a RAM pode ser **o jeito de ler**, e não o que ler. O mmap com falhas de página mediu ~436 MB/s (1 processo) e ~1.158 MB/s (6 em paralelo); a leitura direta mediu ~3.400 MB/s. Teste: o mesmo trace do Qwen3-30B, com **LRU nos dois casos**, mudando só a leitura: (a) mmap com falhas de página (valores medidos), (b) leitura direta em lotes alinhados e ordenados pela posição no disco. Orçamentos de 5 % a 50 %, NVMe e SATA, com o cálculo limpo. A leitura direta é medida de novo com os Experts reais do GGUF (`FILE_FLAG_NO_BUFFERING`), e o mmap também no SATA. Se (b) ganhar mais de ~30 % de tempo por token sobre (a), um **leitor próprio de Experts para o llama.cpp** (com ou sem previsão) vira a principal candidata para a Fase 2. |
| 14/12/2026 | **Calibração:** quando o cálculo limpo sair, dizer qual das duas explicações pesa mais para os 282,6 ms (Q4_K_M) contra os 158 ms (Q3_K_S): a leitura lenta por mmap (inclusive o primeiro prompt com o cache frio, logo depois de carregar) ou o cálculo do Q4_K_M custando mais que a proporção de tamanho. |

| 01/01/2027 | **Ajuste do cálculo:** a escala por bytes ativos errou mais de 25 %. O cálculo passou a ser o tempo medido do Q3_K_S menos a leitura por falta de página (131,1 ms/token); 81,5 ms fica como sensibilidade. |
| 01/01/2027 | **Banda da leitura direta:** medida com o padrão de um motor, um lote ordenado por token e camada (2.020 a 2.535 MB/s), em vez da fila sempre cheia (~3.400 MB/s). Vale para a hipótese exploratória. |
| 01/01/2027 | **Pré-carga com duas regras:** a do plano e uma variante que põe a pré-carga na fila depois da demanda, porque a do plano quase nunca age com pouca memória. |

## Pull requests (empilhados)

1. `docs`: RESULTADOS da Fase 1, ADR 0001 e este plano.
2. `exp`: cálculo limpo, nota sobre a GPU, SATA com Experts do Qwen.
3. `feat(sim)`: modo `--mmap` e calibração.
4. `feat(sim)`: interface de descarte, políticas 1–6, testes de realizabilidade.
5. `exp`: varreduras da Parte 2 e o critério.
6. `feat`/`exp`: pré-carga com confiança (Parte 3).
7. `exp`: outros modelos (Parte 4).
8. `docs`: RESULTADOS da Fase 1.5, ADR 0002 e o relatório final.
