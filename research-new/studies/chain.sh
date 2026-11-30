#!/bin/bash
# Waits for study 1, reads it out, then runs study 2 and reads that out.
cd "/home/gal-ashkenazi/code/RNN Research/NewRNN"
S1=research-new/studies/s1_start_rule
S2=research-new/studies/s2_start_spread
log() { echo "[$(date -Is)] $*" >> research-new/studies/chain.log; }

log "waiting for study 1 (pid 64184)"
while kill -0 64184 2>/dev/null; do sleep 60; done
log "study 1 exited; rows: $(wc -l < $S1/results/curves.csv)"

python3 $S1/src/analyze_s1.py > $S1/logs/analysis.txt 2>&1
log "study 1 analysis exit=$?"

log "study 2 pilot"
julia --project=. --threads=18 $S2/src/run_s2.jl --pilot 36 > $S2/logs/pilot.log 2>&1
log "study 2 run"
julia --project=. --threads=18 $S2/src/run_s2.jl > $S2/logs/run_s2.log 2>&1
log "study 2 exit=$?; rows: $(wc -l < $S2/results/runs.csv)"

python3 $S2/src/analyze_s2.py > $S2/logs/analysis.txt 2>&1
log "study 2 analysis exit=$?"
echo "BOTH DONE $(date -Is)" > research-new/studies/ALL_DONE
