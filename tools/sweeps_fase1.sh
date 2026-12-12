#!/bin/sh
# Phase 1 simulator sweeps on the Qwen3-30B-A3B Q3_K_S Trace (the criterion's model).
#   sh tools/sweeps_fase1.sh            (from the repository root; ~2-2.5 h on 6 processes)
# Every run writes its CSV and the exact command next to it in docs/data/simulacoes/.
# A configuration whose CSV exists is skipped; an interrupted one resumes from its
# .partial.jsonl, so the script can simply be run again.
set -e
T=D:/reator-engine-data/traces/qwen3-30b-q3ks.rtrace
O=docs/data/simulacoes
NVME=docs/data/disco/2026-12-11-nvme-qwen3-30b-q3ks.json
SATA=docs/data/disco/2026-12-09-sata-olmoe.json
CALC=docs/data/calculo/2026-12-11-qwen3-30b-q3ks.json
SUB=lru,belady,pop,oracle,graph:next:k4,graph:next:k8,graph:next+token:k8,profile-detect:next:k8

run() {
    name=$1
    shift
    out=$O/qwen3-30b-q3ks-$name.csv
    echo "$(date +%T) $name"
    if [ -f "$out" ]; then
        echo "$out já existe"
    else
        uv run python tools/simulate.py $T --jobs 6 "$@" --out "$out"
    fi
}

run nvme --disk $NVME --compute $CALC
run nvme-calculo --disk $NVME --compute $CALC --compute-scales 0.25,0.5,2 --policies $SUB
run nvme-contiguo --disk $NVME --pattern contiguous --compute $CALC --policies $SUB
run nvme-area5 --disk $NVME --compute $CALC --prefetch-area 0.05 --policies $SUB
run nvme-reset --disk $NVME --compute $CALC --reset-per-prompt --policies $SUB
run sata --disk $SATA --compute $CALC --policies $SUB
run hd --assume-disk HD:100 --compute $CALC --policies $SUB
echo "$(date +%T) fim"
