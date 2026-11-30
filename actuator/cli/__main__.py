"""``python -m actuator.cli`` — the same entry point as the ``actuator`` script.

Useful before an editable install exists, and it keeps the two spellings from
drifting: both call :func:`actuator.cli.main`.
"""

import sys

from actuator.cli import main

if __name__ == "__main__":
    sys.exit(main())
