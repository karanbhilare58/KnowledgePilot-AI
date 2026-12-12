# Claim-to-evidence verification evaluation

Dataset: claim-verification-v2
Model: openai/gpt-oss-120b
Run time UTC: 2026-12-12T10:00:16.208204+00:00
Cases: 37
Accuracy: 0.973
Macro F1: 0.957

| Verdict | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| supported | 21 | 1.000 | 1.000 | 1.000 |
| contradicted | 10 | 1.000 | 0.900 | 0.947 |
| insufficient | 6 | 0.857 | 1.000 | 0.923 |

Labels are project-authored provisional annotations, not independently human-validated gold judgments.
A high score on this small suite does not prove production verifier reliability.

## Incorrect cases

CV020: expected contradicted, predicted insufficient. The passage indicates only some models support non‑text inputs, not that every model does.
