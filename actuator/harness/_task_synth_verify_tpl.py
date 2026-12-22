"""Standalone pytest-fallback test runner embedded dynamically into synthesized Harbor ``tests/test.sh`` scripts."""

from __future__ import annotations

import importlib.util
import inspect
import pathlib
import sys
import traceback
import unittest


def _run_tests(test_dir_arg: str) -> int:
    test_dir = pathlib.Path(test_dir_arg).resolve()
    if str(test_dir) not in sys.path:
        sys.path.append(str(test_dir))
    failed = False
    ran = 0
    test_paths = sorted(
        p
        for p in test_dir.rglob("*.py")
        if p.is_file() and (p.name.startswith("test_") or p.name.endswith("_test.py"))
    )
    for idx, path in enumerate(test_paths):
        parent_str = str(path.parent)
        if parent_str not in sys.path:
            sys.path.append(parent_str)
        spec = importlib.util.spec_from_file_location(f"_actuator_test_{idx}_{path.stem}", path)
        if spec is None or spec.loader is None:
            continue
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        suite = unittest.defaultTestLoader.loadTestsFromModule(mod)
        if suite.countTestCases():
            res = unittest.TextTestRunner(verbosity=0).run(suite)
            ran += res.testsRun
            if not res.wasSuccessful():
                failed = True
        for name, obj in sorted(inspect.getmembers(mod, inspect.isfunction)):
            if name.startswith("test_") and getattr(obj, "__module__", None) == mod.__name__:
                ran += 1
                try:
                    obj()
                except Exception:
                    traceback.print_exc()
                    failed = True
    return 0 if (ran > 0 and not failed) else 1


if __name__ == "__main__":
    sys.exit(_run_tests(sys.argv[1]))
