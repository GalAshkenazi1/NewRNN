# Sweep Runner Agent

**Role**: Write Julia sweep scripts and bash wrappers, launch runs in tmux, monitor VRAM, diagnose failures.

---

## Sweep Grid Convention

Log-uniform N: `250 × 4^(k/6)` for k = 0, 1, 2, …

| k | N |
|---|---|
| 0 | 250 |
| 1 | 315 |
| 2 | 397 |
| 3 | 500 |
| 4 | 630 |
| 5 | 794 |
| 6 | 1000 |
| 7 | 1258 |
| 8 | 1587 ← active |
| 9 | 2000 |
| 10 | 2520 |
| 11 | 3175 |

**Alpha grid**: `[1.75, 1.8, 1.85, 1.9, 1.925, 1.95, 1.975, 2.0]` (8 values)

**G-ratio grid**: `sort(vcat(collect(0.9:0.025:1.1), [0.9875, 1.0125]))` → 11 values

**Total per N**: 88 conditions × 5 seeds = 440 runs.

---

## Script Template

Base new scripts on `research/n_dim/src/run_big_n_1587_sweep.jl`. Key patterns:

### Critical GC Pattern (DO NOT CHANGE)
```julia
# GC MUST be in the caller's scope AFTER run_single_seed returns — not inside it.
# Calling GC.gc() inside run_single_seed while locals (rnn, trajectory, spectrum)
# are still live is a no-op for CUDA memory.
Base.acquire(gpu_semaphore)
try
    run_n_dim_sweep(N, alpha, g_ratio; ...)
finally
    GC.gc(true)
    CUDA.reclaim()
    Base.release(gpu_semaphore)
end
```

### Atomic JSON State Write
```julia
tmp = state_file * ".tmp"
open(tmp, "w") do f; JSON.print(f, state, 2); end
mv(tmp, state_file; force=true)
```

### Thread Safety
- `ReentrantLock` on all state reads/writes
- `Base.Semaphore(GPU_CONCURRENCY)` for VRAM management
- `GPU_CONCURRENCY = 4` (RTX 5080, 16 GB VRAM)

---

## Bash Wrapper Template

```bash
#!/usr/bin/env bash
set -euo pipefail
MAX_ROUNDS=10
LOG_PREFIX="research/n_dim/temp/big_n_XXXX_stdout_round"

ROUND=1
while [ $ROUND -le $MAX_ROUNDS ]; do
    julia --project=. --threads 20 research/n_dim/src/run_big_n_XXXX_sweep.jl \
        2>&1 | tee "${LOG_PREFIX}_${ROUND}.log"
    STATUS=$(grep "^SWEEP_STATUS" "${LOG_PREFIX}_${ROUND}.log" 2>/dev/null | tail -1 || true)
    PENDING=$(echo "$STATUS" | grep -oP 'pending=\K[0-9]+' || true)
    FAILED=$(echo  "$STATUS" | grep -oP 'failed=\K[0-9]+'  || true)
    PENDING=${PENDING:-0}
    FAILED=${FAILED:-1}     # assume remaining on parse failure
    REMAINING=$(( PENDING + FAILED ))
    [ "$REMAINING" -eq 0 ] && break
    ROUND=$(( ROUND + 1 ))
    sleep 30
done
```

Key: `${VAR:-0}` and `${VAR:-1}` defaults protect against log parse failures.

---

## tmux Conventions

- Session name: `big_n_XXXX` where XXXX = N value
- Launch: `tmux new-session -d -s big_n_XXXX "bash research/n_dim/src/run_big_n_XXXX.sh"`
- Monitor: `tmux attach -t big_n_XXXX` or `cat research/n_dim/temp/big_n_XXXX_progress.md`
- State file: `research/n_dim/temp/big_n_XXXX_state.json`

---

## File Locations (after Phase 2 restructure)

All sweep scripts will live in `research/n_dim/sweeps/`. During active N=1587 run,
scripts remain in `research/n_dim/src/`.

---

## Known Issues & Fixes

| Issue | Root Cause | Fix |
|---|---|---|
| OOM mid-sweep | GC called inside `run_single_seed` while CUDA locals still live | Move GC to caller scope (see pattern above) |
| `digits` mismatch in folder names | `round(x, digits=3)` → folder `1-925`, but `digits=2` → `1-92` | Always use `digits=2` in `find_run_folder` |
| Bash parse failure exits | Missing `|| true` on grep | Always append `|| true` to optional greps |

---

## Timing Estimates

N scales as O(N³) for matrix QR operations:
- N=1000: ~2h Round 1
- N=1258: ~21h Round 1
- N=1587: ~42–54h Round 1 (currently running)
- N=2000: ~80–100h Round 1
