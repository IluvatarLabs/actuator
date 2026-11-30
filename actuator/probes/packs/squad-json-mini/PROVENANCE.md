# squad-json-mini

Source: https://github.com/rajpurkar/SQuAD-explorer at `eee5fdbf62f8613a7812b03419e6b29617b74fd1`.

SQuAD v1.1 dev; flatten article/paragraph/question order, retain contexts at most 1600 characters, random.Random(0).sample(eligible, 64), sorted by original row index. All annotated answer alternatives retained. Training: independently sample 256 rows from the official train split.

Source split: `dataset/dev-v1.1.json`; this is a small development subset, not an official SQuAD leaderboard evaluation or evidence of unseen pretraining data.

Scoring reimplements the released SQuAD v1.1 exact-match convention: lowercase, remove ASCII punctuation and articles, collapse whitespace, accept any annotated alternative. The answer must also be returned as a single JSON string field. Wrong values in valid JSON fail.

[Released reference evaluator](https://github.com/allenai/bi-att-flow/blob/master/squad/evaluate-v1.1.py). Reproduction script: `actuator/probes/_extract/squad_json_mini.py`.

Prompt SHA-256: `7c87de26ee8833012f49fa808d59daae149bce007e9debd0082c0b62ad93ac09`. Training split/IDs and source hashes: `examples/data/squad-json-provenance.json`. The existing manifest records the source attribution metadata.
