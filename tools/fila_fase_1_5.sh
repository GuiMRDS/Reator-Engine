#!/bin/sh
# Phase 1.5, Part 1.1 and Part 4 (docs/PLANO-fase-1-5.md), unattended:
#   sh tools/fila_fase_1_5.sh        (from the repository root)
# 1. waits until 9 GB of RAM are free (AGENTS.md, lowered to 9 GB in PLANO-fase-1);
# 2. clean compute: OLMoE Q8_0 locked in RAM, 3 runs; scaled to the Qwen files;
# 3. the recording queue docs/data/traces/fila-fase-1-5.json (it re-checks RAM per block).
# The compute measurement also waits for simulator sweeps to end: they would steal the CPU.
# Started by the Windows task "Reator Engine - fila Fase 1.5" (02:00) through
# D:/reator-engine-data/fase15/fila.cmd, so it runs with the app closed.
set -e
M=D:/reator-engine-data/models
until uv run python -c "import psutil,sys; sys.exit(psutil.virtual_memory().available < 9*2**30)"; do
    echo "$(date +%T) esperando 9 GB de RAM livre"
    sleep 300
done
C=docs/data/calculo/2027-01-01-olmoe-q8-limpo.json
if [ ! -f "$C" ]; then
    while uv run python -c "import psutil,sys; sys.exit(not any('simulate.py' in ' '.join(p.info['cmdline'] or []) for p in psutil.process_iter(['cmdline'])))"; do
        echo "$(date +%T) esperando a varredura do simulador terminar"
        sleep 300
    done
    uv run python tools/measure_compute.py --model $M/OLMoE-1B-7B-0125-Instruct-Q8_0.gguf \
        --label olmoe-q8-limpo --mlock --wait-quiet-s 7200 --runs 3 -n 128 --out "$C"
    uv run python tools/scale_compute.py --measured "$C" \
        --from $M/OLMoE-1B-7B-0125-Instruct-Q8_0.gguf \
        --to $M/Qwen_Qwen3-30B-A3B-Instruct-2507-Q3_K_S.gguf \
        --to $M/Qwen_Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf \
        --to $M/Qwen_Qwen3.6-35B-A3B-Q4_K_M.gguf \
        --out docs/data/calculo/2027-01-01-escala-limpo.json
    echo "$(date +%T) calculo limpo pronto"
fi
uv run python tools/record_queue.py docs/data/traces/fila-fase-1-5.json --min-free-gb 9
echo "$(date +%T) fila terminou"
