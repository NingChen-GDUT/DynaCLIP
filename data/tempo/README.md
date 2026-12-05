# TEMPO training annotations

Each record pairs a video ID with a caption, the two events and their temporal relation. The training split contains 18,878 captions with `before` and 9,549 with `after`. [Scored annotations](tempoTL+didemo+CL_train.json.gz) · [Installation and checksum](../../README.md#scored-tempo-training-set)

| JSON field | Meaning | Observed range |
| --- | --- | ---: |
| `Abstraction_Score` | Abstractness of the action expressed in the caption | 0–10 |
| `similarity_score` | Semantic similarity score | 2–9 |
| `Total Score` | Arithmetic mean of the two scores | 2–9 |

Annotation `before_42895`, for example, has an abstractness score of 3 and a similarity score of 4, giving a total score of 3.5. The benchmark curriculum groups the full training split as follows.

| Difficulty tier | Total score | Examples |
| --- | --- | ---: |
| Easy | Below 5 | 10,382 |
| Intermediate | At least 5 and below 7 | 14,485 |
| Hard | At least 7 | 3,560 |
