# Validação da captura — OLMoE-1B-7B Q8_0

Confere se o `moe-trace` grava os Experts que o roteador do llama.cpp de fato escolheu, antes de gravar os Traces completos.

**Resultado:** passou em todas as verificações (`olmoe-q8-validacao.json`, `"ok": true`).

| Verificação | Resultado |
|---|---|
| Experts distintos em cada linha | sim |
| Experts gravados = top-8 das probabilidades do roteador | 788 de 788 linhas |
| Pesos gravados = probabilidades dos Experts escolhidos | erro máximo 0,0 (pesos sem normalização, como o OLMoE usa) |
| Camadas com uso uniforme (sinal de leitura sem strides) | 0 de 16 |
| Texto gerado = saída do `llama-completion` (greedy) | 3 de 3 prompts |

Na comparação de texto, o validador desfaz o que o `llama-completion` acrescenta ao imprimir:
- a quebra de linha antes do texto;
- o CRLF do Windows;
- o `[end of text]` no fim.

Ele para um token antes do `-n` (gerou 255 tokens, contra 256 do `moe-trace`), então a comparação vai até o fim do texto mais curto.

## Máquina e versões

- Máquina de referência (`AGENTS.md`), só CPU, 6 threads. RAM livre no início: 8,6 GB.
  - A regra de 12 GB vale para gravações longas. Esta levou 56 s.
- llama.cpp `1579b02545274244eb159d204218d8dfab37baf0`.
- Modelo: `OLMoE-1B-7B-0125-Instruct-Q8_0.gguf`, SHA-256 no cabeçalho do Trace (confere com o Hugging Face).
- Prompts: `prompts/` desta pasta, um por tipo (código, português, matemática).

## Comandos

```sh
uv run python tools/record_traces.py \
  --model D:/reator-engine-data/models/OLMoE-1B-7B-0125-Instruct-Q8_0.gguf \
  --name olmoe-q8-validacao --prompts docs/data/traces/validacao/prompts \
  --out D:/reator-engine-data/traces/olmoe-validacao.rtrace \
  --probs-out D:/reator-engine-data/traces/olmoe-validacao.probs.f32 --min-free-gb 8

# referência: o mesmo texto formatado (olmoe-validacao.prompts.jsonl), um arquivo por prompt
llama-completion -m OLMoE-1B-7B-0125-Instruct-Q8_0.gguf -f promptN.txt -n 256 --temp 0 \
  --seed 1234 -t 6 -c 4096 -b 4096 -ub 4096 -ngl 0 -no-cnv --no-display-prompt > refN.txt

uv run python tools/validate_capture.py D:/reator-engine-data/traces/olmoe-validacao.rtrace \
  --probs D:/reator-engine-data/traces/olmoe-validacao.probs.f32 \
  --reference ref0.txt --reference ref1.txt --reference ref2.txt \
  --json docs/data/traces/validacao/olmoe-q8-validacao.json
```

## Arquivos (fora do git, em `D:\reator-engine-data\traces\`)

| Arquivo | SHA-256 |
|---|---|
| `olmoe-validacao.rtrace` | `6c1015c3f1a8b617c22a330eaf80c5f2b4b6cb969c33a7ad01bc8b0bb4b1bcb0` |
| `olmoe-validacao.probs.f32` | `ddfbba7104d76732470641f86df8c8dead1f5d18bbe68a78b37799afdb5e9d58` |
| `olmoe-validacao.prompts.jsonl` | `a1af5d3b62148f566917714ee522ecc7e5ede72891def1cc24f078356b27804c` |

Tokens: 113 de prompt (36 + 39 + 38) e 675 gerados (256 + 256 + 163), ~14 tokens/s.

## Correção encontrada pela validação

A primeira tentativa falhou: na fase de prompt, a última camada gravou só os Experts do último token.

- **Causa:** o llama.cpp descarta, antes do FFN da última camada, as linhas que não geram saída (`inp_out_ids`).
- **Correção:** o `moe-trace` agora pede saída para todos os tokens do prompt. A amostragem continua lendo os logits do último.
