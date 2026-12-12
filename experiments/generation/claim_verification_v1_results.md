# Claim-to-evidence verification evaluation

Dataset: claim-verification-v1
Model: openai/gpt-oss-120b
Run time UTC: 2026-12-12T09:49:10.459981+00:00
Cases: 37
Accuracy: 0.919
Macro F1: 0.882

| Verdict | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| supported | 21 | 1.000 | 0.952 | 0.976 |
| contradicted | 10 | 0.900 | 0.900 | 0.900 |
| insufficient | 6 | 0.714 | 0.833 | 0.769 |

Labels are project-authored provisional annotations, not independently human-validated gold judgments.
A high score on this small suite does not prove production verifier reliability.

## Incorrect cases

CV004: expected contradicted, predicted insufficient. Passage does not mention the `service_started` condition; no evidence to support or contradict the claim.
CV021: expected supported, predicted insufficient. Passage confirms the methods are recommended for retrieval but does not mention their ability to apply query/document prompts or task settings.
CV033: expected insufficient, predicted contradicted. Passage warns that indexes add overhead and do not guarantee faster INSERTs, contradicting the claim.
