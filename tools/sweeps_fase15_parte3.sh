#!/bin/sh
# Phase 1.5 Part 3: confidence-gated pre-load on top of per-layer:prop:lfu, the best cache
# of Part 2. Qwen3-30B-A3B Q3_K_S Trace, clean compute, NVMe, SATA and HD (assumed).
#   sh tools/sweeps_fase15_parte3.sh [nvme|sata|hd ...]     (from the repository root)
# Every threshold and top-K is measured on the test folds. Picking the best of them there
# is optimistic; if even that one fails the criterion, no honest choice can pass.
# Resumable: an interrupted run continues from its .partial.jsonl.
set -e
T=D:/reator-engine-data/traces/qwen3-30b-q3ks.rtrace
O=docs/data/simulacoes/fase-1-5
MS=81.53031435645981   # docs/data/calculo/2027-01-01-escala-limpo.json, active bytes
POL=preload:k2:queued,preload:k4:queued,preload:t0.3:queued,preload:t0.5:queued,preload:t0.7:queued
POL=$POL,preload:k2,preload:k4,preload:t0.3,preload:t0.5,preload:t0.7
for disk in ${@:-nvme sata hd}; do
    case $disk in
    nvme) D="--disk docs/data/disco/2026-12-11-nvme-qwen3-30b-q3ks.json" ;;
    sata) D="--disk docs/data/disco/2026-12-14-sata-qwen3-30b-q3ks.json" ;;
    hd) D="--assume-disk HD:100" ;;
    esac
    out=$O/qwen3-30b-q3ks-parte3-$disk.csv
    echo "$(date +%T) parte 3 $disk"
    if [ ! -f "$out" ]; then
        uv run python tools/keep_awake.py uv run python tools/simulate.py $T \
            --jobs "${JOBS:-5}" $D --compute-ms-per-token $MS --policies $POL --out "$out"
    fi
done
echo "$(date +%T) fim"
