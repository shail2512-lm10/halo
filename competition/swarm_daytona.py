"""Create one private Daytona CPU sandbox per Halo grading session."""

import logging
import math
import os
import time
from functools import cache
from http import HTTPStatus
from uuid import uuid4

from halo.environments.sandbox.base import SandboxExecutor
from halo.environments.sandbox.inlined_source import PROGRAM_RUNNER_FILES, inlined_source
from halo.environments.sandbox.limits import (
    SANDBOX_DEFAULT_COMPILE_MEMORY_MB,
    SANDBOX_DEFAULT_COMPILE_TIMEOUT,
    ProgramLimits,
)
from halo.environments.sandbox.results import SandboxInfraError
from halo.environments.sandbox.runner_messages import encode
from halo.environments.sandbox.runner_session import (
    EXCHANGE_OVERHEAD_SECONDS,
    SESSION_UIDS,
    RunnerSession,
    decode_reply,
)
from halo.environments.tasks.coding.grading import GradingSpec
from halo.environments.tasks.coding.swarm_grading import build_swarm_grading

logger = logging.getLogger(__name__)
RUNNER_ROOT = "/var/tmp/halo-grader"
UPLOAD_DIR = "/tmp/halo-grader-staging"
UPLOAD_PATH = f"{UPLOAD_DIR}/payload"


@cache
def _client_and_params():
    from daytona import Daytona  # noqa: PLC0415 - optional Daytona backend
    from daytona.v0 import CreateSandboxFromSnapshotParams  # noqa: PLC0415 - optional Daytona backend

    return Daytona().v0, CreateSandboxFromSnapshotParams


class DaytonaSandbox(SandboxExecutor):
    isolated = True

    def __init__(self, *, memory_limit_mb=1024):
        if not os.environ.get("DAYTONA_API_KEY"):
            raise ValueError("Load DAYTONA_API_KEY to create grading sandboxes")
        self.client, self.params_type = _client_and_params()
        self.limits = ProgramLimits(
            memory_limit_mb=memory_limit_mb, compile_timeout=SANDBOX_DEFAULT_COMPILE_TIMEOUT,
            compile_memory_limit_mb=SANDBOX_DEFAULT_COMPILE_MEMORY_MB,
        )

    def open_session(self):
        return DaytonaSession(self)


class DaytonaSession(RunnerSession):
    def __init__(self, executor):
        super().__init__(f"{RUNNER_ROOT}/session", uid=SESSION_UIDS[0], limits=executor.limits, interpreter="/usr/bin/python3")
        self.executor = executor
        self.name = f"halo-swarm-{uuid4().hex}"
        self.sandbox = None
        self.closed = False

    def _bootstrap(self):
        self.sandbox = self.executor.client.create(
            self.executor.params_type(
                name=self.name, public=False, network_block_all=True, auto_stop_interval=10, auto_delete_interval=0,
            ),
            timeout=90,
        )
        self.sandbox.refresh_data()
        if self.sandbox.network_block_all is not True:
            raise SandboxInfraError("Daytona did not apply the required outbound firewall")
        staging = self.sandbox.process.exec(f"install -d -m 700 {UPLOAD_DIR}", timeout=15)
        if staging.exit_code:
            raise SandboxInfraError("Daytona could not initialize the private upload directory")
        self.sandbox.fs.upload_file(inlined_source(PROGRAM_RUNNER_FILES).encode(), UPLOAD_PATH)
        result = self.sandbox.process.exec(
            f"sudo -n install -d -m 711 {RUNNER_ROOT} && "
            f"sudo -n install -m 600 {UPLOAD_PATH} {RUNNER_ROOT}/runner.py && rm -f {UPLOAD_PATH}",
            timeout=15,
        )
        if result.exit_code:
            raise SandboxInfraError("Daytona could not initialize the root-owned program runner")

    def exchange(self, request, *, deadline):
        if self.closed:
            raise SandboxInfraError("The Daytona workspace has been closed")
        try:
            if self.sandbox is None:
                self._bootstrap()
            self.sandbox.fs.upload_file(encode(request).encode(), UPLOAD_PATH)
            result = self.sandbox.process.exec(
                f"sudo -n install -m 600 {UPLOAD_PATH} {RUNNER_ROOT}/request.json && "
                f"rm -f {UPLOAD_PATH} && "
                f"sudo -n {self.interpreter} -I {RUNNER_ROOT}/runner.py {RUNNER_ROOT}/request.json",
                timeout=math.ceil(deadline + EXCHANGE_OVERHEAD_SECONDS),
            )
            if result.exit_code:
                raise SandboxInfraError(f"Daytona runner exited with status {result.exit_code}")
            return decode_reply(result.result)
        except Exception as error:
            self.close()
            if isinstance(error, SandboxInfraError):
                raise
            raise SandboxInfraError(f"Daytona workspace request failed: {type(error).__name__}") from error

    def close(self):
        if self.closed:
            return
        self.closed = True
        sandbox, self.sandbox = self.sandbox, None
        if sandbox is None:
            return
        for attempt in range(2):
            try:
                sandbox.delete(timeout=15)
                return
            except Exception as error:
                status = getattr(error, "status_code", None)
                if status == HTTPStatus.NOT_FOUND:
                    return
                if status == HTTPStatus.CONFLICT and attempt == 0:
                    time.sleep(1)
                    continue
                logger.warning("Daytona could not delete %s before its idle expiry: %s", self.name, type(error).__name__)
                return


def build_competition_grading(backend, *, timeout=5.0, memory_limit_mb=1024, max_output_size=65536, **options):
    if backend != "daytona":
        return build_swarm_grading(
            backend, timeout=timeout, memory_limit_mb=memory_limit_mb, max_output_size=max_output_size, **options,
        )
    return GradingSpec(
        DaytonaSandbox(memory_limit_mb=memory_limit_mb), comparison="tokens", default_timeout=timeout,
        max_time_limit=timeout, max_output_size=max_output_size,
    )
