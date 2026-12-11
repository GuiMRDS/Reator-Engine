#!/bin/sh
# Phase 1 simulator sweeps on the Qwen3-30B-A3B Q3_K_S Trace (the criterion's model).
#   sh tools/sweeps_fase1.sh            (from the repository root; ~1-1.5 h on 6 processes)
# Every run writes its CSV and the exact command next to it in docs/data/simulacoes/.
set -e
T=D:/reator-engine-data/traces/qwen3-30b-q3ks.rtrace
O=docs/data/simulacoes
NVME=docs/data/disco/2026-12-11-nvme-qwen3-30b-q3ks.json
SATA=docs/data/disco/2026-12-09-sata-olmoe.json
CALC=docs/data/calculo/2026-12-11-qwen3-30b-q3ks.json
SUB=lru,belady,pop,oracle,graph:next:k4,graph:next:k8,graph:next+token:k8,profile-detect:next:k8
SIM="uv run python tools/simulate.py $T --jobs 6"

echo "$(date +%T) principal"
$SIM --disk $NVME --compute $CALC --out $O/qwen3-30b-q3ks-nvme.csv
echo "$(date +%T) calculo"
$SIM --disk $NVME --compute $CALC --compute-scales 0.25,0.5,2 --policies $SUB \
    --out $O/qwen3-30b-q3ks-nvme-calculo.csv
echo "$(date +%T) contiguo"
$SIM --disk $NVME --pattern contiguous --compute $CALC --policies $SUB \
    --out $O/qwen3-30b-q3ks-nvme-contiguo.csv
echo "$(date +%T) area5"
$SIM --disk $NVME --compute $CALC --prefetch-area 0.05 --policies $SUB \
    --out $O/qwen3-30b-q3ks-nvme-area5.csv
echo "$(date +%T) reset"
$SIM --disk $NVME --compute $CALC --reset-per-prompt --policies $SUB \
    --out $O/qwen3-30b-q3ks-nvme-reset.csv
echo "$(date +%T) sata"
$SIM --disk $SATA --compute $CALC --policies $SUB --out $O/qwen3-30b-q3ks-sata.csv
echo "$(date +%T) hd"
$SIM --assume-disk HD:100 --compute $CALC --policies $SUB --out $O/qwen3-30b-q3ks-hd.csv
echo "$(date +%T) fim"
