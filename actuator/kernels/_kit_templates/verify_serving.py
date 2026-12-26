"""Standalone integrity check for a sealed Actuator serving-kit."""

import json
import runpy
from pathlib import Path

KIT = Path(__file__).resolve().parent
problems = runpy.run_path(str(KIT / "vllm" / "launch.py"))["verify_manifest"](KIT)
print(json.dumps({"ok": not problems, "problems": problems}, indent=2))
raise SystemExit(2 if problems else 0)
