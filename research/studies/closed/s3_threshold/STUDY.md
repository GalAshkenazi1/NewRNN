---
question: Does the reported chaos onset survive a resolved-sign test?
status: closed
corpus: [levy_n3000]
started: 2026-11
---

## Question

g*_MLE is located by a sign change in a numerically small quantity. This asks whether the crossing is resolved or is noise around zero.

## Method

Re-read the MLE curves under explicit sign-resolution rules and compared the resulting crossings.

## Produced

`results/studies/s3_threshold/` — `crossings.csv`, `summary_by_rule.csv`

## Findings

The threshold rule used by the landmark stage comes from here.

## Rebuild

```bash
python3 research/studies/closed/s3_threshold/src/analyze_s3.py
```
