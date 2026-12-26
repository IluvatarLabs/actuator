"""``python -m actuator.cli``: the ``actuator`` command, also where nothing is installed."""

import sys

from actuator.cli import main

if __name__ == "__main__":
    sys.exit(main())
