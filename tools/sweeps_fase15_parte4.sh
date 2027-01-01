#!/bin/sh
# Phase 1.5 Part 4: the best cache policies of Part 2 on OLMoE and Qwen3.6-35B-A3B.
#   sh tools/sweeps_fase15_parte4.sh [olmoe-q8|qwen3.6-35b-100 ...]     (from the repository root)
# No pre-load, so bytes decide and one run per budget and fold serves every disk and compute
# (see tools/sweeps_fase15_parte2.sh). The compute below only fills the CSV's time column.
set -e
T=D:/reator-engine-data/traces
O=docs/data/simulacoes/fase-1-5
NVME=docs/data/disco/2026-12-11-nvme-qwen3-30b-q3ks.json
POL=lru,belady,lfu-decay:tune,per-layer:fixed:lfu,per-layer:prop:lfu
run() {
    out=$O/$1-parte4.csv
    n=$(wc -l < "$T/$1.rtrace.done")
    if [ "$n" -ne "$3" ]; then  # never simulate a recording still in progress
        echo "$1: $n de $3 prompts gravados, gravação incompleta"
        exit 1
    fi
    echo "$(date +%T) $1"
    [ -f "$out" ] || uv run python tools/keep_awake.py uv run python tools/simulate.py \
        $T/$1.rtrace --jobs "${JOBS:-5}" --disk $NVME --compute-ms-per-token $2 \
        --policies $POL --out "$out"
}
for m in ${@:-olmoe-q8 qwen3.6-35b-100}; do
    case $m in
    olmoe-q8) run $m 63.77 200 ;;
    qwen3.6-35b-100) run $m 111.21157353028028 100 ;;  # docs/data/calculo/2027-01-01-escala-limpo.json
    *) echo "modelo desconhecido: $m"; exit 1 ;;
    esac
done
echo "$(date +%T) fim"
