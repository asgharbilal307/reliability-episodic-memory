# Results summary

Seeds: [0]  |  Models answering: ['qwen2.5-3b-instruct-q4_k_m.gguf']

## Success on real bugs (evaluation phase)

| Agent | n | Success | 95% CI | Per seed |
|---|---|---|---|---|
| A: No memory | 20 | 55.0% | [35.0%, 75.0%] | 55% |
| B: Similarity-only | 20 | 85.0% | [70.0%, 100.0%] | 85% |
| Ours: Reliability-aware | 20 | 75.0% | [55.0%, 90.0%] | 75% |

## Paired comparisons (same seed + task)

| Comparison | n | Difference | 95% CI | first-only wins | second-only wins | McNemar p |
|---|---|---|---|---|---|---|
| Ours vs A | 20 | +20.0% | [+0.0%, +40.0%] | 5 | 1 | 0.219 |
| Ours vs B | 20 | -10.0% | [-25.0%, +0.0%] | 0 | 2 | 0.500 |
| B vs A | 20 | +30.0% | [+10.0%, +50.0%] | 6 | 0 | 0.031 |

## Per bug category

| Agent | off_by_one | type_error | scope_error | logic_error |
|---|---|---|---|---|
| A: No memory | 50% (n=8) | 83% (n=6) | 50% (n=2) | 25% (n=4) |
| B: Similarity-only | 88% (n=8) | 100% (n=6) | 100% (n=2) | 50% (n=4) |
| Ours: Reliability-aware | 88% (n=8) | 83% (n=6) | 100% (n=2) | 25% (n=4) |

## Similarity-vs-reliability gap (Ours, by memory ID)

- Top-1 differs in 7/20 episodes (35.0%)
- Success when the policies disagree: 85.7%; when they agree: 69.2%

## Retrieval quality (evaluation retrievals)

| Agent | retrieved | distinct memories | false-memory rate (SR<0.3, ≥3 uses) | share from successful episodes |
|---|---|---|---|---|
| B: Similarity-only | 60 | 29 | 0.0% (n=22) | 83.3% |
| Ours: Reliability-aware | 60 | 26 | 0.0% (n=24) | 80.0% |

## Confidence calibration (each retrieval = one prediction)

| Agent | events | ECE | Spearman ρ | mean confidence | mean outcome |
|---|---|---|---|---|---|
| B: Similarity-only | 114 | 0.032 | 0.079 | 0.79 | 0.75 |
| Ours: Reliability-aware | 114 | 0.086 | 0.107 | 0.79 | 0.70 |

## Learning-curve slope (success per batch of 10)

- A: No memory: slope +0.1000 (p=0.000)
- B: Similarity-only: slope -0.1000 (p=0.000)
- Ours: Reliability-aware: slope +0.1000 (p=0.000)
