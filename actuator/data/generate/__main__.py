"""CLI entrypoint for ``python -m actuator.data.generate SPEC.json``."""

from __future__ import annotations

import sys

from actuator.data.generate.filtering import _filter_from_spec

if __name__ == "__main__":
    raise SystemExit(_filter_from_spec(sys.argv[1]))
