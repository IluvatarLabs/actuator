---
schema_version: "1.3"
agent:
  timeout_sec: 120
verifier:
  timeout_sec: 30
---
# fix-add

## prompt

The function `add(a, b)` in `/app/add.py` should return the sum of `a` and `b`, but it returns the wrong result. Fix the file so that `add(2, 3)` returns 5.
