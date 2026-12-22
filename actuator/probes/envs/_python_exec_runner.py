"""Isolated child runner for ``env:python-exec`` and ``env:sci-code`` (executed via ``python -I -c``)."""

import sys


def _confine(job):
    import os

    if os.name != "posix":
        return "READY"
    import resource

    def cap(kind, value):
        hard = resource.getrlimit(kind)[1]
        if hard != resource.RLIM_INFINITY:
            value = min(value, hard)
        resource.setrlimit(kind, (value, value))

    needed = [p for p in sys.path if p and os.path.isdir(p)]
    if os.geteuid() == 0:
        try:
            os.setgroups([])
            os.setgid(job["account"])
            os.setuid(job["account"])
        except OSError as exc:
            return "REFUSE root " + str(exc)
        if os.getuid() == 0 or os.geteuid() == 0:
            return "REFUSE root"
        for p in needed:
            if not os.access(p, os.R_OK | os.X_OK):
                return "REFUSE unreadable " + p
    try:
        cap(resource.RLIMIT_CPU, job["cpu_seconds"])
        if sys.platform.startswith("linux"):
            cap(resource.RLIMIT_AS, job["memory_bytes"])
        cap(resource.RLIMIT_FSIZE, job["file_bytes"])
        resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))
    except (OSError, ValueError) as exc:
        return "REFUSE limit " + str(exc)
    try:
        pid = os.fork()
    except OSError:
        return "READY"
    if pid == 0:
        os._exit(0)
    os.waitpid(pid, 0)
    return "REFUSE nproc"


class _BlockActuator:
    @staticmethod
    def find_spec(fullname, path=None, target=None):
        if fullname == "actuator" or fullname.startswith("actuator."):
            raise ModuleNotFoundError("No module named 'actuator'", name=fullname)
        return None


def _scrub_sys_path():
    import os

    cwd = os.path.abspath(os.getcwd())
    kept = []
    for entry in sys.path:
        if not entry or entry == ".":
            continue
        try:
            res = os.path.abspath(entry)
        except OSError:
            continue
        if res == cwd or (
            os.path.isfile(os.path.join(res, "pyproject.toml"))
            and os.path.isdir(os.path.join(res, "actuator"))
        ):
            continue
        kept.append(entry)
    sys.path[:] = kept
    sys.path_importer_cache.clear()
    for mod in list(sys.modules):
        if mod == "actuator" or mod.startswith("actuator."):
            sys.modules.pop(mod, None)
    sys.meta_path.insert(0, _BlockActuator)


def _make_tokenizer(max_depth, max_tokens, sci_types):
    import numbers

    _isinstance = isinstance
    _int = int
    _float = float
    _complex = complex
    _bytes = bytes
    _str = str
    _type = type
    _len = len
    _range = range
    _max = max
    _dict = dict
    _list = list
    _tuple = tuple
    _frozenset = frozenset
    _set = set
    _getattr = getattr
    _bytearray = bytearray
    _memoryview = memoryview
    _ValueError = ValueError
    _TypeError = TypeError
    rem = max_tokens

    def tokens(value, out, depth):
        nonlocal rem
        if depth > max_depth:
            raise _ValueError("value nested too deeply")
        if rem <= 0:
            raise _ValueError("value too large")
        rem -= 1
        if value is None or value is True or value is False:
            out.append(["v", value])
        elif _isinstance(value, _str):
            out.append(["v", _str.__str__(value)])
        elif _isinstance(value, numbers.Integral):
            out.append(["v", _int(value)])
        elif _isinstance(value, numbers.Real):
            out.append(["v", _float(value)])
        elif _isinstance(value, numbers.Complex):
            c = _complex(value)
            out.append(["complex", c.real, c.imag])
        elif _isinstance(value, (_bytes, _bytearray, _memoryview)):
            out.append(["bytes", _bytes(value).hex()])
        elif _isinstance(value, _range):
            out.append(["range", value.start, value.stop, value.step])
        elif _type(value).__module__ == "numpy" and _getattr(value, "ndim", None) == 0:
            rem += 1
            tokens(value.item(), out, depth)
        elif (
            sci_types and _type(value).__module__ == "numpy" and _type(value).__name__ == "ndarray"
        ):
            if _int(_getattr(value, "size", 0)) > rem:
                raise _ValueError("value too large")
            rem += 1
            tokens(value.tolist(), out, depth + 1)
        elif (
            sci_types
            and _type(value).__module__.startswith("pandas.")
            and _type(value).__name__ == "DataFrame"
        ):
            if _len(value) * _max(_len(_getattr(value, "columns", ())), 1) * 2 > rem:
                raise _ValueError("value too large")
            rem += 1
            tokens(value.to_dict(orient="records"), out, depth + 1)
        elif _isinstance(value, _dict):
            count = 0
            for k, v in value.items():
                tokens(k, out, depth + 1)
                tokens(v, out, depth + 1)
                count += 1
            out.append(["dict", count])
        else:
            for kind in (_list, _tuple, _frozenset, _set):
                if _isinstance(value, kind):
                    count = 0
                    for item in value:
                        tokens(item, out, depth + 1)
                        count += 1
                    out.append([kind.__name__, count])
                    return
            raise _TypeError("produced a " + _type(value).__name__ + ", not a plain value")

    return tokens


def _run_expressions(code, expressions, tokens, row_timeout, per_test, dumps):
    import os
    import signal
    import time

    _eval = eval
    _isinstance = isinstance
    _len = len
    _min = min
    _max = max
    _type = type
    _str = str
    _BaseException = BaseException
    _monotonic = time.monotonic
    _sig = getattr(signal, "signal", None)
    _itimer = getattr(signal, "setitimer", None)
    _SIGALRM = getattr(signal, "SIGALRM", None)
    _ITIMER = getattr(signal, "ITIMER_REAL", None)
    _can_timer = os.name == "posix" and all(
        x is not None for x in (_sig, _itimer, _SIGALRM, _ITIMER)
    )

    class _TestTimeout(_BaseException):
        pass

    def _on_alarm(_signum, _frame):
        if _can_timer:
            _itimer(_ITIMER, 0.0)
        raise _TestTimeout()

    def _timer(sec):
        if _can_timer:
            if sec > 0.0:
                _sig(_SIGALRM, _on_alarm)
            _itimer(_ITIMER, sec)

    def describe(exc):
        try:
            return (_type(exc).__name__ + ": " + _str(exc))[:300]
        except _BaseException:
            return "an error"

    lines = []
    ns = {}
    deadline = _monotonic() + row_timeout
    try:
        _timer(_max(0.01, row_timeout))
        exec(compile(code, "<solution>", "exec"), ns)
        _timer(0.0)
    except _TestTimeout:
        _timer(0.0)
        return [dumps({"error": "row time budget exhausted"})] * _len(expressions)
    except _BaseException as exc:
        _timer(0.0)
        return [dumps({"error": "the code failed: " + describe(exc)})] * _len(expressions)

    for expr in expressions:
        rem = deadline - _monotonic()
        if rem <= 0:
            lines.append(dumps({"error": "row time budget exhausted"}))
            continue
        try:
            _timer(_max(0.01, _min(per_test, rem)))
            if _isinstance(expr, _BaseException):
                raise expr
            out = []
            tokens(_eval(expr, ns), out, 0)
            _timer(0.0)
            lines.append(dumps({"value": out}))
        except _TestTimeout:
            lines.append(dumps({"error": "test timed out"}))
        except _BaseException as exc:
            lines.append(dumps({"error": describe(exc)}))
        finally:
            _timer(0.0)
    return lines


def _main():
    _scrub_sys_path()
    import io
    import json
    import os

    dumps = json.JSONEncoder().encode
    _open = open
    _int = int
    _float = float
    _len = len
    _mv = memoryview
    _write = os.write
    _close = os.close
    _BaseException = BaseException

    def _write_all(fd, payload):
        view = _mv(payload)
        written = 0
        while written < _len(view):
            try:
                step = _write(fd, view[written:])
            except OSError:
                break
            if step <= 0:
                break
            written += step

    job = json.loads(sys.stdin.read())
    sys.stdin.close()
    sys.stdin = io.StringIO("")
    sys.__stdin__ = io.StringIO("")
    sys.argv = ["<solution>"]
    to_stdout = bool(job.get("result_stdout"))
    proto_fd, result = (
        (os.dup(1), None) if to_stdout else (-1, _open(job["result_name"], "w", encoding="utf-8"))
    )
    expressions = []
    for idx, src in enumerate(job["expressions"]):
        try:
            expressions.append(compile(src, "<test %d>" % idx, "eval"))
        except _BaseException as exc:
            expressions.append(exc)
    tokens = _make_tokenizer(
        _int(job.get("max_depth", 100)),
        _int(job.get("max_tokens", 50000)),
        bool(job.get("sci_types", False)),
    )
    row_t = _float(job.get("timeout", 3.0))
    per_t = _float(job.get("per_test_timeout", row_t))
    status = _confine(job)
    if to_stdout:
        _write_all(proto_fd, (status + "\n").encode("utf-8"))
    else:
        sys.stdout.write(status + "\n")
        sys.stdout.flush()
    if status != "READY":
        _close(proto_fd) if to_stdout else result.close()
        return
    quiet = os.open(os.devnull, os.O_WRONLY)
    os.dup2(quiet, 1)
    os.dup2(quiet, 2)
    os.close(quiet)
    payload_text = (
        '{"results": ['
        + ", ".join(_run_expressions(job["code"], expressions, tokens, row_t, per_t, dumps))
        + "]}"
    )
    if to_stdout:
        _write_all(proto_fd, payload_text.encode("utf-8"))
        _close(proto_fd)
    else:
        result.write(payload_text)
        result.close()


if __name__ == "__main__":
    _main()
