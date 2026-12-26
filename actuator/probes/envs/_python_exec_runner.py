"""Runs in the confined child of ``env:python-exec`` and ``env:sci-code`` (``python -I -c``).

Reads one job from stdin, limits itself, runs the model's code, then writes ``READY`` and each
expression's value to stdout behind a key the code is never given.
"""

import builtins
import functools
import io
import json
import numbers
import os
import signal
import sys
import time

# Names looked up here first, so code that replaces a builtin does not change how it is checked.
globals().update({k: v for k, v in vars(builtins).items() if not k.startswith("__")})
_write = os.write
_now = time.monotonic
_alarm = getattr(signal, "setitimer", None)


# json's C encoder, made now: the Python half of ``json`` is open to change by the code.
_parts = json.encoder.c_make_encoder(
    None, None, json.encoder.encode_basestring_ascii, None, ": ", ", ", False, False, True
)


def _encode(value):
    return "".join(_parts(value, 0))


def _limit(job):
    """Drop every privilege the code does not need; return READY, or REFUSE and why."""
    if os.name != "posix":
        return "READY"
    import resource

    def cap(kind, value):
        hard = resource.getrlimit(kind)[1]
        value = value if hard == resource.RLIM_INFINITY else min(value, hard)
        resource.setrlimit(kind, (value, value))

    if os.geteuid() == 0:
        needed = [p for p in sys.path if p and os.path.isdir(p)]
        try:
            os.setgroups([])
            os.setgid(job["account"])
            os.setuid(job["account"])
        except OSError as exc:
            return "REFUSE root " + str(exc)
        if os.getuid() == 0 or os.geteuid() == 0:
            return "REFUSE root"
        for path in needed:
            if not os.access(path, os.R_OK | os.X_OK):
                return "REFUSE unreadable " + path
    try:
        cap(resource.RLIMIT_CPU, job["cpu_seconds"])
        if sys.platform.startswith("linux"):
            cap(resource.RLIMIT_AS, job["memory_bytes"])
        cap(resource.RLIMIT_FSIZE, job["file_bytes"])
        resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))
    except (OSError, ValueError) as exc:
        return "REFUSE limit " + str(exc)
    try:
        child = os.fork()
    except OSError:
        return "READY"
    if child == 0:
        os._exit(0)
    os.waitpid(child, 0)
    return "REFUSE nproc"


def _hide():
    """Keep this program, this package and so the starter tasks' hidden tests out of reach."""
    here = os.path.abspath(os.getcwd())

    def kept(entry):
        folder = os.path.abspath(entry)
        checkout = os.path.isfile(os.path.join(folder, "pyproject.toml"))
        checkout = checkout and os.path.isdir(os.path.join(folder, "actuator"))
        return entry not in ("", ".") and folder != here and not checkout

    sys.path[:] = filter(kept, sys.path)
    sys.path_importer_cache.clear()
    sys.modules["actuator"] = None  # importing it now fails
    sys.modules["__main__"] = type(sys)("__main__")


class _Encoder:
    """Turn a value into a postfix list of plain parts, within limits on size and depth."""

    def __init__(self, job):
        self.left = job["max_tokens"]
        self.max_depth = job["max_depth"]
        self.tables = job["sci_types"]

    def _library(self, value):
        """A NumPy or pandas value as plain Python, else the value itself."""
        kind = type(value)
        if kind.__module__ == "numpy" and getattr(value, "ndim", None) == 0:
            return value.item()
        if not self.tables:
            return value
        if kind.__module__ == "numpy" and kind.__name__ == "ndarray":
            size = value.size
            plain = value.tolist
        elif kind.__module__.startswith("pandas.") and kind.__name__ == "DataFrame":
            size = 2 * len(value) * max(len(value.columns), 1)
            plain = functools.partial(value.to_dict, orient="records")
        else:
            return value
        if size > self.left:
            raise ValueError("value too large")
        return plain()

    def add(self, value, out, depth=0):
        if depth > self.max_depth:
            raise ValueError("value nested too deeply")
        if self.left <= 0:
            raise ValueError("value too large")
        self.left -= 1
        if value is None or value is True or value is False:
            part = ["v", value]
        elif isinstance(value, str):
            part = ["v", str.__str__(value)]
        elif isinstance(value, numbers.Integral):
            part = ["v", int(value)]
        elif isinstance(value, numbers.Real):
            part = ["v", float(value)]
        elif isinstance(value, numbers.Complex):
            value = complex(value)
            part = ["complex", value.real, value.imag]
        elif isinstance(value, (bytes, bytearray, memoryview)):
            part = ["bytes", bytes(value).hex()]
        elif isinstance(value, range):
            part = ["range", value.start, value.stop, value.step]
        else:
            plain = self._library(value)
            if plain is not value:
                return self.add(plain, out, depth)
            part = self._container(value, out, depth)
        out.append(part)

    def _container(self, value, out, depth):
        for kind in (dict, list, tuple, frozenset, set):
            if isinstance(value, kind):
                count = 0
                for item in value.items() if kind is dict else value:
                    for part in item if kind is dict else (item,):
                        self.add(part, out, depth + 1)
                    count += 1
                return [kind.__name__, count]
        raise TypeError("produced a " + type(value).__name__ + ", not a plain value")


class _OutOfTime(BaseException):
    """Not an ``Exception``, so the code's own error handling does not catch it."""


def _ring(signum, frame):
    raise _OutOfTime


# The code can ask for the alarm's handler, so that function knows no other name of this program.
_ring = type(_ring)(_ring.__code__, {"_OutOfTime": _OutOfTime})


def _within(seconds, work):
    """``(value, None)``, or ``(None, why)`` when it raised or ran past ``seconds``."""
    try:
        if _alarm is not None:
            signal.signal(signal.SIGALRM, _ring)
            _alarm(signal.ITIMER_REAL, max(0.01, seconds))
        try:
            return work(), None
        finally:
            if _alarm is not None:
                _alarm(signal.ITIMER_REAL, 0.0)
    except _OutOfTime:
        return None, "out of time"
    except BaseException as exc:
        try:
            return None, (type(exc).__name__ + ": " + str(exc))[:300]
        except BaseException:
            return None, "an error"


def _results(job, code, expressions):
    space = {}
    stop = _now() + job["timeout"]
    encoder = _Encoder(job)
    _, failed = _within(job["timeout"], lambda: exec(compile(code, "<solution>", "exec"), space))
    if failed:
        late = failed == "out of time"
        why = "row time budget exhausted" if late else "the code failed: " + failed
        return [_encode({"error": why})] * len(expressions)

    def value_of(expression):
        if isinstance(expression, BaseException):
            raise expression
        out = []
        encoder.add(eval(expression, space), out)
        return out

    lines = []
    for expression in expressions:
        left = stop - _now()
        value = None
        failed = "row time budget exhausted"
        if left > 0:
            seconds = min(job["per_test_timeout"], left)
            value, failed = _within(seconds, lambda e=expression: value_of(e))
            failed = "test timed out" if failed == "out of time" else failed
        lines.append(_encode({"error": failed} if failed else {"value": value}))
    return lines


def _send(fd, text):
    data = text.encode("utf-8")
    while data:
        try:
            data = data[_write(fd, data) :]
        except OSError:
            return


def _compiled(source, number):
    try:
        return compile(source, "<test %d>" % number, "eval")
    except BaseException as exc:
        return exc


def _main():
    _hide()
    job = json.loads(sys.stdin.read())
    sys.stdin.close()
    sys.stdin = sys.__stdin__ = io.StringIO("")
    sys.argv = ["<solution>"]
    out = os.dup(1)
    key = job.pop("key")
    code = job.pop("code")
    expressions = [_compiled(e, i) for i, e in enumerate(job.pop("expressions"))]
    status = _limit(job)
    _send(out, status + "\n")
    if status != "READY":
        return
    quiet = os.open(os.devnull, os.O_WRONLY)
    os.dup2(quiet, 1)
    os.dup2(quiet, 2)
    os.close(quiet)
    results = ", ".join(_results(job, code, expressions))
    _send(out, key + '{"results": [' + results + "]}")


if __name__ == "__main__":
    _main()
