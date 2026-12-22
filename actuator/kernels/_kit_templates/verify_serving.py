"""Standalone integrity and preflight verifier for an Actuator serving-kit."""

from __future__ import annotations

import json
from pathlib import Path


def main() -> int:
    kit_root = Path(__file__).resolve().parent
    from actuator.kernels.serving_kit import preflight_serving_mode, verify_serving_kit  # noqa: PLC0415

    ok, problems = verify_serving_kit(kit_root)
    if not ok:
        print(json.dumps({"ok": False, "stage": "manifest", "problems": problems}, indent=2))
        return 2
    modes_doc = json.loads((kit_root / "modes.json").read_text(encoding="utf-8"))
    pf = preflight_serving_mode(kit_root, mode_name=str(modes_doc.get("default_mode") or ""))
    print(json.dumps({"ok": pf.ok, "manifest_ok": True, "preflight": pf.as_dict()}, indent=2))
    return 0 if pf.ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
