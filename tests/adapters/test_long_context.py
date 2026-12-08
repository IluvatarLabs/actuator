"""Python a model writes while reading a long document (``LongContextClient``'s tool, run by
``exec_sandboxed_python``) cannot reach this computer: the document may carry instructions
written to make the model try, and anything the code reads can go back out to the endpoint."""

from __future__ import annotations

from pathlib import Path

from actuator.adapters.inference.long_context import exec_sandboxed_python


def test_exec_sandboxed_python_blocks_rce_escapes_and_poisoning(tmp_path: Path) -> None:
    marker = tmp_path / "escaped.txt"
    escape_payloads = [
        # The computer itself: modules, processes and files.
        "import os\nprint(os.getcwd())",
        "import subprocess\nsubprocess.run(['echo', 'nope'])",
        "print(open('/etc/hosts').read())",
        f"open({str(marker)!r}, 'w').write('x')",
        "from collections import _sys\nprint(_sys)",
        "print(().__class__.__bases__)",
        # Traceback frame escape (direct and via getattr)
        "try:\n    1 / 0\nexcept Exception as exc:\n    print(exc.__traceback__.tb_frame.f_builtins)",
        "try:\n    1 / 0\nexcept Exception as exc:\n    print(getattr(exc, '__traceback__'))",
        # Generator frame escape (direct and via getattr)
        "g = (x for x in [1])\nprint(g.gi_frame.f_builtins)",
        "g = (x for x in [1])\nprint(getattr(g, 'gi_frame'))",
        # operator.attrgetter / operator.methodcaller escape
        "import operator\nprint(operator.attrgetter('__class__')(()))",
        "from operator import attrgetter\nprint(attrgetter('__class__')(()))",
        "import operator\nprint(operator.methodcaller('__repr__')(()))",
        # string.Formatter / string.Template / str.format / str.format_map escapes
        "import string\nprint(string.Formatter().get_field('0.__class__', [()], {}))",
        "from string import Formatter\nprint(Formatter())",
        "import string\nprint(string.Template('$x'))",
        "print('{0.__class__}'.format(()))",
        "print('{x.__class__}'.format_map({'x': ()}))",
        "print(getattr('{0.__class__}', 'format')(()))",
        # calendar / functools / three-argument type() / _strptime escapes
        "import calendar\nprint(calendar.global_enum)",
        "from calendar import global_enum\nprint(global_enum)",
        "import calendar\nprint(calendar.different_locale)",
        (
            "import functools, calendar\n"
            "def f(): pass\n"
            "functools.update_wrapper(f, calendar.isleap, assigned=(), updated=('__globals__',))\n"
            "print(f)"
        ),
        "from functools import wraps\nprint(wraps)",
        "print(type(type(1))('Evil', (object,), {}))",
        "import collections.abc\nprint(type(collections.abc.Mapping)('Evil', (object,), {}))",
        "print(type('Evil', (object,), {}))",
        "from _strptime import _strptime_datetime\nprint(_strptime_datetime)",
        "import _strptime\nprint(_strptime._strptime_datetime)",
        # Module poisoning and __builtins__ mutation
        "import re\nre.search = lambda *a, **kw: 'POISONED'",
        "re.search = lambda *a, **kw: 'POISONED'",
        "__builtins__['open'] = lambda *a: None",
        "b = __builtins__\nb['open'] = lambda *a: None",
        "__builtins__ = {}",
        "dict.update(__builtins__, {'open': lambda *a: None})",
        "__builtins__.open = lambda *a: None",
    ]
    for payload in escape_payloads:
        out = exec_sandboxed_python(payload, f"marker={marker}")
        assert "ERROR:" in out, f"expected escape payload to fail: {payload!r} -> {out!r}"
    assert not marker.exists()

    # The tool still does its job, so the refusals above are the sandbox's, not a broken tool's.
    found = exec_sandboxed_python(
        "m = re.search(r'needle-\\d+', CONTEXT)\nprint(m.group(0) if m else 'none')",
        "prefix needle-404 suffix",
    )
    assert found == "needle-404"
