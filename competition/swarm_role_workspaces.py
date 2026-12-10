"""Isolated role sessions and permission checks for authored swarm workspaces."""

import asyncio
import json
import logging
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import PurePosixPath

from competition.swarm_training_search import fixture_search_queries, search_training_web
from competition.swarm_workspace_search import WorkspaceSearch
from halo.environments.sandbox.results import SandboxAgentFault, SandboxInfraError
from halo.environments.tasks.coding.verdicts import DEFAULT_FLOAT_TOLERANCE, compare_tokens
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter
from halo.environments.tools.toolsets import (
    build_session_bash_tools,
    build_session_code_tools,
    build_session_file_tools,
)

logger = logging.getLogger(__name__)
_SESSION = ContextVar("swarm_role_workspace")
_CLOCK = ContextVar("swarm_role_clock")
_SEARCH = ContextVar("swarm_role_search")
_LIVE_SEARCH_SESSION = ContextVar("swarm_role_live_search")
WORKSPACE_FAMILIES = {"repository", "terminal", "service", "artifact"}
WORKSPACE_TURNS_PER_ROLE = 4


def _path(value):
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or not path.parts or path.as_posix() != value:
        raise ValueError("use an explicitly allowed relative workspace path")
    return value


@dataclass
class SimulatedClock:
    now: int
    end: int
    schedule: list[dict]

    def advance(self, ticks, session):
        if type(ticks) is not int or ticks < 1 or self.now + ticks > self.end:
            raise SandboxAgentFault(f"advance_time needs positive integer ticks and time at most {self.end}")
        end = self.now + ticks
        for event in self.schedule:
            if self.now < event["at"] <= end:
                session.write_file(event["path"], event["content"])
        self.now = end
        return f"Simulated time: {end}"


def _advance_time(ticks):
    clock = _CLOCK.get()
    if clock is None:
        raise SandboxAgentFault("this workspace has no clock")
    return clock.advance(ticks, _SESSION.get())


def _search_catalog(query):
    catalog = _SEARCH.get()
    if catalog is None:
        raise SandboxAgentFault("this workspace has no search catalog")
    try:
        return catalog.search(query)
    except ValueError as exc:
        return f"Tool refused: {exc}"


@dataclass
class RoleWorkspaceSession:
    session: object
    sandbox: object
    clock: SimulatedClock | None
    catalog: WorkspaceSearch | None
    search_completed: bool = False


async def _search_web(query):
    state = _LIVE_SEARCH_SESSION.get()
    if state is None:
        raise SandboxAgentFault("web search requires an active workspace session")
    result = await asyncio.to_thread(search_training_web, query)
    state.search_completed |= bool(result["results"])
    return json.dumps(result, ensure_ascii=False)


class RoleWorkspaces:
    def __init__(self, *, live_search=False):
        self.registry = NativeToolRegistry.combine(
            build_session_file_tools(_SESSION.get),
            build_session_code_tools(_SESSION.get, timeout=5.0, tool_name="run_code"),
            build_session_bash_tools(_SESSION.get, timeout=5.0),
        )
        self.registry.register(NativeTool(
            name="advance_time", description="Advance the synthetic service clock and apply its scheduled updates.",
            parameters=[ToolParameter(name="ticks", type="integer", description="Positive clock ticks to advance")],
            handler=_advance_time,
        ))
        self.registry.register(NativeTool(
            name="search_catalog",
            description=(
                "Search original frozen fixture documents by title words. Returns up to three matching documents "
                "with their text. Add a title word to narrow the search."
            ),
            parameters=[ToolParameter(name="query", type="string", description="Plain title words to match")],
            handler=_search_catalog,
        ))
        if live_search:
            self.registry.register(NativeTool(
                name="search_web",
                description="Search the public web with an exact query listed in this training workspace.",
                parameters=[ToolParameter(name="query", type="string", description="An exact allowed public search query")],
                async_handler=_search_web,
            ))
        self.sessions = {}

    @staticmethod
    def _clock(fixture):
        if "advance_time" not in fixture["tools"]:
            return None
        schedule = sorted(fixture["schedule"], key=lambda event: event["at"])
        if not schedule or any(
            type(event["at"]) is not int or event["at"] < 1 or _path(event["path"]) not in fixture["writable"]
            for event in schedule
        ):
            raise ValueError("scheduled updates must target declared writable files at positive integer times")
        return SimulatedClock(0, schedule[-1]["at"], schedule)

    def start(self, episode, fixture, build_sandbox):
        if episode not in self.sessions:
            fixture_search_queries(fixture)
            clock = self._clock(fixture)
            catalog = WorkspaceSearch(fixture["search_documents"]) if "search_catalog" in fixture["tools"] else None
            sandbox = build_sandbox()
            try:
                if not sandbox.isolated:
                    raise ValueError("swarm workspaces require a network-isolated sandbox")
                session = sandbox.open_session()
                for name, contents in fixture["files"].items():
                    session.write_file(_path(name), contents)
            except BaseException:
                sandbox.close()
                raise
            self.sessions[episode] = RoleWorkspaceSession(session, sandbox, clock, catalog)
        return self.sessions[episode].session

    def release(self, episode):
        if (owned := self.sessions.pop(episode, None)) is not None:
            try:
                owned.session.close()
            finally:
                owned.sandbox.close()

    def search_web_completed(self, episode):
        """Return whether this role retrieved at least one live public source."""
        state = self.sessions.get(episode)
        return state is not None and state.search_completed

    def _validate(self, name, args, fixture):
        if name not in fixture["tools"]:
            raise ValueError("this tool is outside the task's workspace permissions")
        if name in {"read_file", "write_file"}:
            allowed = set(fixture["files"]) | set(fixture["writable"])
            if name == "write_file":
                allowed = set(fixture["writable"])
            if _path(args["path"]) not in allowed:
                raise ValueError("this file is outside the task's workspace permissions")
        if name == "run_bash_command" and args["command"] not in fixture.get("commands", []):
            raise ValueError("this command is outside the task's workspace permissions")
        if name == "search_web" and args["query"] not in fixture_search_queries(fixture):
            raise ValueError("use an exact public search query listed for this workspace")

    async def call(self, name, arguments, fixture, session, *, episode=None):
        tool = self.registry.get(name)
        if tool is None:
            return "Unknown workspace tool."
        try:
            args = tool.bind(arguments, for_async=True)
            self._validate(name, args, fixture)
        except (TypeError, ValueError) as exc:
            return f"Tool refused: {exc}"
        binding = _SESSION.set(session)
        state = self.sessions.get(episode)
        clock_binding = _CLOCK.set(state.clock if state is not None else None)
        search_binding = _SEARCH.set(state.catalog if state is not None else None)
        live_search_binding = _LIVE_SEARCH_SESSION.set(state)
        try:
            return await tool.execute_async(**args)
        except SandboxAgentFault as exc:
            return f"Tool failed: {exc}"
        finally:
            _LIVE_SEARCH_SESSION.reset(live_search_binding)
            _SEARCH.reset(search_binding)
            _CLOCK.reset(clock_binding)
            _SESSION.reset(binding)

    @staticmethod
    def grade(session, rubric, sandbox):
        """Read submitted contents once. Execute hidden I/O checks in separate fresh sandboxes."""
        for path, expected in rubric.get("files", {}).items():
            actual = session.read_file(_path(path))
            if actual != expected:
                return False
        tests = rubric.get("stdin_tests", [])
        if not tests:
            return bool(rubric.get("files"))
        entry = _path(rubric["entrypoint"])
        source = session.read_file(entry)
        if source is None:
            return False
        files = {path: session.read_file(_path(path)) for path in rubric.get("dependencies", [])}
        if any(contents is None for contents in files.values()):
            return False
        for case in tests:
            result = sandbox.run(source, files=files, stdin=case["input"], timeout=5.0)
            if result.error:
                logger.warning("The separate workspace grader could not run a hidden case")
                raise SandboxInfraError("the separate workspace grader could not run a hidden case")
            if not result.ok or not compare_tokens(case["output"], result.stdout, DEFAULT_FLOAT_TOLERANCE):
                return False
        return True


def workspace_prompt(statement, fixture, drafts, final):
    tools = ", ".join(fixture["tools"])
    role = "Review both proposals and complete the task in your own workspace." if final else "Work on an independent proposal."
    content = f"{statement}\n\nAvailable workspace tools for this task: {tools}."
    queries = fixture_search_queries(fixture)
    if queries:
        content += "\nExact public web queries available:\n" + "\n".join(f"- {query}" for query in queries)
    for index, (proposal, observations) in enumerate(drafts, 1):
        content += f"\n\nExplorer {index} proposal:\n{proposal}\nPublic observations:\n{observations}"
    return [{"role": "system", "content": role}, {"role": "user", "content": content}]


def parse_arguments(call):
    function = call["function"]
    arguments = function["arguments"]
    return function["name"], json.loads(arguments) if isinstance(arguments, str) else arguments
