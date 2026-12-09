# `.rtrace` format, version 1

One file per model and run: the router's choice in every MoE layer for every token, written by `tools/moe-trace` (C++) and read by `reator_engine.trace` (Python). Little-endian throughout.

```
offset  size     field
0       4        magic    "RTRC"
4       2        version  u16 = 1
6       2        flags    u16 = 0 (reserved)
8       4        metalen  u32
12      metalen  meta     UTF-8 JSON object
...     0..7     zero padding to the next multiple of 8
start   n × R    rows
```

There is no row count: the recorder appends rows as tokens are produced, and resumes by truncating to the end of the last complete prompt. A reader refuses a file whose rows section is not a whole number of rows.

## Row

`L` = `n_layers` (MoE layers only), `k` = `top_k`. Row size `R = 16 + 6·L·k` bytes (Qwen3-30B-A3B: 48 × 8 → 2,320 bytes).

| field | type | meaning |
|---|---|---|
| `prompt` | u32 | index into `meta.prompts` |
| `pos` | u32 | position of the token in the sequence (prompt tokens first) |
| `token` | u32 | token id: for prefill, the input token; for decode, the token fed at this step |
| `phase` | u8 | 0 = prefill (Fase de prompt), 1 = decode |
| pad | 3 bytes | zero |
| `experts` | u16[L][k] | chosen routed Experts, in the router's order (highest score first) |
| `weights` | f32[L][k] | the weight each chosen Expert gets in the mix, after the model's normalization |

Rows of one prompt are contiguous and in `pos` order. Layer index `l` in the row is the `l`-th MoE layer; `meta.moe_layers[l]` gives the model's own layer number.

## Metadata

Required (the reader refuses a file without them):

| key | type | meaning |
|---|---|---|
| `model` | object | `name`, `file`, `sha256`, `arch` |
| `n_layers` | int | MoE layers recorded per row |
| `n_experts` | int | routed Experts per layer (≤ 65,535) |
| `top_k` | int | Experts chosen per token per layer |
| `expert_bytes` | int[L] | bytes of one routed Expert per MoE layer (gate + up + down), from the GGUF header (`reator_engine.gguf_sizes`) |
| `prompts` | object[] | `{id, task, ...}` in file order; `task` ∈ `codigo`, `portugues`, `ingles`, `matematica`, `conversa` |

Written by the recorder, kept by the reader, not validated:

| key | meaning |
|---|---|
| `moe_layers` | model layer number of each recorded layer |
| `n_shared` | shared Experts per layer (always run, part of the trunk) |
| `trunk_bytes` | bytes of every non-routed tensor |
| `reads_per_expert` | separate reads one Expert costs in this GGUF (3 for gate/up/down) |
| `llama_cpp_commit` | commit the recorder was built against |
| `sampling` | `temperature`, `seed`, `max_new_tokens`, `chat_template` |
| `tool`, `created` | recorder version and UTC timestamp |

## Why this shape

- **Fixed-size rows** make the file a numpy array (`np.memmap`), so a 100 MB Trace costs no parsing.
- **Weights next to Experts** let the graph weigh its edges by router weight and let us check the capture: weights must follow the model's normalization.
- **Prefill rows kept but marked**: metrics use decode rows only (decision 3); prefill is reported apart.
- **Not compatible with kimi-k3-in-c's `expert_trace.bin`**, which is a flat list of `(layer, expert)` int32 pairs without token boundaries. The simulator's cross-check reads that file directly as a key sequence.
