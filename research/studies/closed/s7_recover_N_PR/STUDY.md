---
question: Can random subsets of the recorded units tell us N and PR(N)?
status: closed
corpus: [levy_n3000]
started: 2026-11
---

## Question

Given only a subsample of units, can the full network size N and its full-network PR be recovered? This is the question an experimentalist recording a fraction of a real circuit faces.

## Method

Synthetic checks first (`src/check_s7.py`, 7 checks), then the recorded corpus at several N.

## Produced

`results/studies/s7_recover_N_PR/`

## Findings

N is **not** recoverable from subsets. PR(N) is recoverable only if N is already known. At N >> T the recording length caps the estimate: 1/PR_T = 1/PR + 1/T.

## Rebuild

```bash
python3 research/studies/closed/s7_recover_N_PR/src/check_s7.py
```
