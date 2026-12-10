"""LiveCodeBench candidate execution and trusted output comparison."""

import ast
import json
import os
import selectors
import subprocess
import time
from contextlib import contextmanager
from decimal import Decimal, DecimalException

from halo.environments.sandbox.bubblewrap import (
    BubblewrapSandbox,
    _jail_reaper,
    _with_filter_fd,
)
from halo.environments.sandbox.languages import require_language
from halo.environments.sandbox.local import sandbox_execution_gate

_FRAME_BYTES = 8 * 1024 * 1024

# Only the pinned execution helpers and the candidate run inside the namespace. The
# controller sends one input at a time and compares each output on the host.
CANDIDATE = """
import contextlib
import io
import json
import signal
import sys

from testing_util import (
    Capturing, TimeoutException, call_method, clean_if_name, compile_code,
    get_function, import_string, make_function, reliability_guard, timeout_handler,
)

channel_in, channel_out = sys.stdin, sys.stdout
def send(payload):
    channel_out.write(json.dumps(payload) + "\\n")
    channel_out.flush()

def ordinary(value, depth=0):
    if depth > 128:
        return False
    if type(value) in (str, int, bool, float, complex, bytes, type(None)):
        return True
    if type(value) is dict:
        return all(ordinary(k, depth + 1) and ordinary(v, depth + 1) for k, v in value.items())
    if type(value) in (list, tuple, set):
        return all(ordinary(x, depth + 1) for x in value)
    return False

sys.set_int_max_str_digits(50000)
signal.signal(signal.SIGALRM, timeout_handler)
reliability_guard()
send({"state": "ready"})
meta = json.loads(channel_in.readline())
fn_name, timeout, program = meta["fn_name"], meta["timeout"], meta["program"]
if fn_name is None:
    code = make_function(clean_if_name(program))
else:
    code = import_string + "\\n\\n" + program
try:
    with contextlib.redirect_stdout(io.StringIO()):
        compiled = compile_code(code, timeout)
        method = get_function(compiled, fn_name if fn_name else "wrapped_function")
except TimeoutException:
    send({"state": "timeout"})
    sys.exit(0)
except Exception:
    method = None
send({"state": "compiled" if method is not None else "failure"})
if method is None:
    sys.exit(0)

for case in channel_in:
    stdin = json.loads(case)
    try:
        with Capturing() as captured:
            signal.alarm(timeout)
            if fn_name is None:
                call_method(method, stdin)
            else:
                output = method(*(json.loads(line) for line in stdin.split("\\n")))
            signal.alarm(0)
        if fn_name is None:
            send({"state": "output", "value": captured[0]})
        else:
            if isinstance(output, tuple):
                output = list(output)
            if ordinary(output):
                send({"state": "output", "value": repr(output)})
            else:
                send({"state": "unsupported"})
    except TimeoutException:
        send({"state": "timeout"})
        break
    except Exception:
        send({"state": "failure"})
        break
    finally:
        signal.alarm(0)
"""


class CandidateProtocolError(ValueError):
    """The candidate exited before returning one bounded output frame."""


class _Channel:
    def __init__(self, process):
        self._read, self._write = process.stdout.fileno(), process.stdin.fileno()
        os.set_blocking(self._read, False)
        os.set_blocking(self._write, False)
        self._pending = bytearray()

    def exchange(self, payload, timeout):
        outgoing = (json.dumps(payload) + "\n").encode() if payload is not None else b""
        if len(outgoing) > _FRAME_BYTES:
            raise ValueError("LiveCodeBench input exceeds the isolated grader frame limit")
        offset = 0
        deadline = time.monotonic() + timeout
        with selectors.DefaultSelector() as selector:
            selector.register(self._read, selectors.EVENT_READ)
            if outgoing:
                selector.register(self._write, selectors.EVENT_WRITE)
            while time.monotonic() < deadline:
                if b"\n" in self._pending and offset == len(outgoing):
                    line, _, tail = self._pending.partition(b"\n")
                    self._pending = tail
                    try:
                        reply = json.loads(line)
                    except (UnicodeError, ValueError, RecursionError) as exc:
                        raise CandidateProtocolError("Invalid output frame") from exc
                    if not isinstance(reply, dict):
                        raise CandidateProtocolError("Invalid output frame")
                    return reply
                for ready, mode in selector.select(max(0, deadline - time.monotonic())):
                    if mode == selectors.EVENT_WRITE:
                        try:
                            offset += os.write(ready.fd, outgoing[offset:offset + 65536])
                        except BrokenPipeError as exc:
                            raise CandidateProtocolError("Candidate closed its input") from exc
                        if offset == len(outgoing):
                            selector.unregister(self._write)
                    else:
                        chunk = os.read(ready.fd, 65536)
                        if not chunk:
                            raise CandidateProtocolError("Candidate closed its output")
                        self._pending.extend(chunk)
                        if len(self._pending) > _FRAME_BYTES:
                            raise CandidateProtocolError("Candidate output exceeds the isolated grader frame limit")
        raise TimeoutError("Candidate did not answer within its execution budget")


@contextmanager
def candidate_channel(sandbox, source, timeout, test_count):
    """Start a fresh network-isolated namespace using Halo's jailed interpreter and limits."""
    if not isinstance(sandbox, BubblewrapSandbox) or not sandbox.isolated:
        raise ValueError("LiveCodeBench requires the network-isolated Bubblewrap backend for streaming grading")
    if sandbox.extra_ro_binds:
        raise ValueError("LiveCodeBench candidate namespaces must not mount additional host files")
    workspace = sandbox._new_workspace()
    try:
        language = require_language("python")
        workspace.write(language.source_name, CANDIDATE)
        workspace.write("testing_util.py", source)
        total_timeout = (timeout + 1) * (test_count + 1) + 5
        with sandbox_execution_gate.slot(), _jail_reaper.held(), sandbox._filter_fd() as fd:
            argv = sandbox._wrap_command(sandbox._run_argv(language), workspace.path)
            argv = sandbox._limit_wrap(_with_filter_fd(argv, fd), sandbox.limits.for_run(language, total_timeout))
            with subprocess.Popen(
                argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                cwd=workspace.path, env=sandbox._child_env(workspace.path), start_new_session=True, pass_fds=(fd,),
            ) as process:
                try:
                    yield _Channel(process)
                finally:
                    sandbox._end_group(process)
    finally:
        workspace.remove()


def matches_output(prediction, expected, *, functional):
    """Compare candidate output against a trusted expected value using the pinned scorer's rules."""
    if functional:
        try:
            value = ast.literal_eval(prediction)
        except (SyntaxError, ValueError, TypeError, RecursionError) as exc:
            raise ValueError("Could not verify the candidate's functional return type") from exc
        return value == json.loads(expected)
    prediction_lines, expected_lines = (text.strip().split("\n") for text in (prediction, expected))
    if len(prediction_lines) != len(expected_lines):
        return False
    for actual, wanted in zip(prediction_lines, expected_lines, strict=True):
        if actual.strip() == wanted.strip():
            continue
        try:
            if [Decimal(x) for x in actual.split()] == [Decimal(x) for x in wanted.split()]:
                continue
        except DecimalException:
            pass
        return False
    return True
