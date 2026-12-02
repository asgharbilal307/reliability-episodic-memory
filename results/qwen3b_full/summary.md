# Results summary

Seeds: [0, 1, 2]  |  Models answering: ['qwen2.5-3b-instruct-q4_k_m.gguf']

## Success on real bugs (evaluation phase)

| Agent | n | Success | 95% CI | Per seed |
|---|---|---|---|---|
| A: No memory | 173 | 56.1% | [48.6%, 63.6%] | 56%, 58%, 55% |
| B: Similarity-only | 173 | 61.3% | [53.8%, 68.8%] | 62%, 64%, 57% |
| Ours: Reliability-aware | 173 | 58.4% | [50.9%, 65.3%] | 56%, 66%, 53% |

## Paired comparisons (same seed + task)

| Comparison | n | Difference | 95% CI | first-only wins | second-only wins | McNemar p |
|---|---|---|---|---|---|---|
| Ours vs A | 173 | +2.3% | [-4.6%, +9.2%] | 22 | 18 | 0.636 |
| Ours vs B | 173 | -2.9% | [-8.7%, +2.9%] | 10 | 15 | 0.424 |
| B vs A | 173 | +5.2% | [-1.7%, +11.6%] | 22 | 13 | 0.175 |

## Per bug category

| Agent | off_by_one | type_error | scope_error | logic_error |
|---|---|---|---|---|
| A: No memory | 55% (n=51) | 94% (n=49) | 25% (n=24) | 35% (n=49) |
| B: Similarity-only | 69% (n=51) | 88% (n=49) | 46% (n=24) | 35% (n=49) |
| Ours: Reliability-aware | 59% (n=51) | 84% (n=49) | 54% (n=24) | 35% (n=49) |

## Similarity-vs-reliability gap (Ours, by memory ID)

- Top-1 differs in 76/173 episodes (43.9%)
- Success when the policies disagree: 59.2%; when they agree: 57.7%

## Retrieval quality (evaluation retrievals)

| Agent | retrieved | distinct memories | false-memory rate (SR<0.3, ≥3 uses) | share from successful episodes |
|---|---|---|---|---|
| B: Similarity-only | 519 | 221 | 2.1% (n=195) | 64.5% |
| Ours: Reliability-aware | 519 | 201 | 0.5% (n=194) | 62.6% |

## Confidence calibration (each retrieval = one prediction)

| Agent | events | ECE | Spearman ρ | mean confidence | mean outcome |
|---|---|---|---|---|---|
| B: Similarity-only | 954 | 0.155 | 0.013 | 0.77 | 0.61 |
| Ours: Reliability-aware | 954 | 0.184 | 0.052 | 0.78 | 0.60 |

## Learning-curve slope (success per batch of 10)

- A: No memory: slope +0.0284 (p=0.156)
- B: Similarity-only: slope +0.0079 (p=0.711)
- Ours: Reliability-aware: slope +0.0070 (p=0.716)
