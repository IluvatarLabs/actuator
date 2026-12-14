"""Print 1 when /app/add.py adds correctly, else 0 (errors are caught: no crash handler runs)."""

import sys

sys.path.insert(0, "/app")
try:
    from add import add

    ok = add(2, 3) == 5 and add(-4, 10) == 6
except Exception:  # noqa: BLE001
    ok = False
print(1 if ok else 0)
