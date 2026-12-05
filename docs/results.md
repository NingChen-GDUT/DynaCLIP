# Downstream evaluation and TEMPO ablations

## Downstream evaluation

Table II evaluates transfer to MSRVTT text-to-video retrieval, AGQA temporal question answering and two action-to-video retrieval benchmarks. The first column identifies the dataset used to adapt the model before zero-shot evaluation. [ICDM paper, Table II](https://doi.org/10.1109/ICDM65498.2025.00019)

| Adaptation dataset | Method | MSRVTT R@1 | MSRVTT R@5 | MSRVTT R@10 | AGQA accuracy | SSv2 mAP | Temporal mAP |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| — | None | 12.4 | 16.1 | 21.2 | 49.9 | 3.4 | 15.7 |
| TEMPO | VideoCLIP | 12.0 | 29.3 | 37.3 | 50.8 | 3.9 | 15.9 |
| TEMPO | TACT | 12.8 | 24.2 | 31.2 | 57.1 | 4.1 | 16.1 |
| TEMPO | UniMD | 13.3 | 24.6 | 32.5 | 52.2 | 3.6 | 16.6 |
| TEMPO | DynaCLIP | 14.8 | 25.8 | 33.9 | 57.5 | 4.3 | 20.5 |
| Charades | VideoCLIP | 12.3 | 25.8 | 33.6 | 50.5 | 4.1 | 13.7 |
| Charades | TACT | 11.7 | 25.2 | 32.4 | 53.8 | 4.0 | 14.1 |
| Charades | UniMD | 9.8 | 22.0 | 28.4 | 44.3 | 3.6 | 13.0 |
| Charades | DynaCLIP | 13.5 | 26.6 | 34.3 | 54.1 | 4.0 | 17.5 |
| CharadesEgo | VideoCLIP | 13.1 | 27.5 | 34.5 | 49.7 | 4.0 | 14.7 |
| CharadesEgo | TACT | 11.1 | 24.6 | 30.6 | 52.4 | 3.0 | 13.5 |
| CharadesEgo | UniMD | 10.5 | 22.4 | 28.8 | 51.3 | 2.8 | 13.3 |
| CharadesEgo | DynaCLIP | 11.3 | 24.9 | 31.2 | 52.6 | 3.2 | 14.1 |

## TEMPO ablations

Table III compares the curriculum, the prompt mixture and the full DynaCLIP model on TEMPO. [ICDM paper, Table III](https://doi.org/10.1109/ICDM65498.2025.00019)

| Method | R@1 (%) ↑ | MedR ↓ | A<sub>time</sub> (%) ↑ |
| --- | ---: | ---: | ---: |
| TACT | 6.9 | 13.0 | 66.0 |
| Ours (CL) | 7.8 | 13.0 | 66.5 |
| Ours (APMoE) | 7.5 | 12.0 | 66.2 |
| Ours (CL+APPO) | 7.7 | 12.0 | 66.7 |
| Ours (DynaCLIP) | 7.4 | 11.5 | 67.5 |
