#!/bin/sh
# Phase 1.5 Part 2: cache policies without pre-load, Qwen3-30B-A3B Q3_K_S Trace.
#   sh tools/sweeps_fase15_parte2.sh     (from the repository root)
# Without pre-load the policies never look at the clock, so one run per budget and fold
# gives every disk and every compute (tests/test_cache_policies.py,
# test_without_preload_time_is_compute_plus_reads): seconds per token =
# compute + demand bytes / bandwidth. tools/report_fase15.py rebuilds the times for NVMe,
# SATA and HD and for clean compute x0.5/1/2 from this CSV.
# Resumable: an interrupted run continues from its .partial.jsonl.
set -e
T=D:/reator-engine-data/traces/qwen3-30b-q3ks.rtrace
O=docs/data/simulacoes/fase-1-5
NVME=docs/data/disco/2026-12-11-nvme-qwen3-30b-q3ks.json
CALC=docs/data/calculo/2026-12-11-qwen3-30b-q3ks.json
POL=lru,belady,lfu-decay:tune,arc,per-layer:fixed:lru,per-layer:prop:lru,per-layer:fixed:lfu,per-layer:prop:lfu,cycle,graph-evict:tune,graph-cycle:tune
out=$O/qwen3-30b-q3ks-parte2.csv
mkdir -p $O
echo "$(date +%T) parte 2"
if [ -f "$out" ]; then
    echo "$out já existe"
else
    uv run python tools/simulate.py $T --jobs "${JOBS:-3}" --disk $NVME --compute $CALC \
        --budgets 5,10,15,20,30,40,50 --policies $POL --out "$out"
fi
echo "$(date +%T) fim"
