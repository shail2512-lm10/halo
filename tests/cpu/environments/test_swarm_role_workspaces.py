"""Each role gets the original fixture and hidden grades read only the final state."""

import asyncio

import pytest

from competition.swarm_role_workspaces import RoleWorkspaces


class Session:
    def __init__(self):
        self.files = {}
        self.closed = False

    def write_file(self, path, content):
        self.files[path] = content

    def read_file(self, path):
        return self.files.get(path)

    def close(self):
        self.closed = True


class Sandbox:
    isolated = True

    def open_session(self):
        return Session()

    def close(self):
        pass


def test_each_role_has_fresh_state_and_tool_permissions_are_enforced():
    sandbox = Sandbox()
    workspaces = RoleWorkspaces()
    fixture = {"files": {"output.txt": "original", "source.txt": "read only"}, "tools": ["write_file"], "writable": ["output.txt"]}
    rubric = {"files": {"output.txt": "reviewer result", "source.txt": "read only"}}

    async def play():
        first = workspaces.start(1, fixture, Sandbox)
        assert "refused" in await workspaces.call("write_file", {"path": "../output.txt", "content": "bad"}, fixture, first)
        assert "refused" in await workspaces.call("write_file", {"path": "source.txt", "content": "bad"}, fixture, first)
        assert "refused" in await workspaces.call("search_catalog", {"query": "source"}, fixture, first)
        await workspaces.call("write_file", {"path": "output.txt", "content": "explorer result"}, fixture, first)
        workspaces.release(1)
        assert first.closed
        reviewer = workspaces.start(1, fixture, Sandbox)
        assert reviewer.files == fixture["files"]
        assert not workspaces.grade(reviewer, rubric, sandbox)
        await workspaces.call("write_file", {"path": "output.txt", "content": "reviewer result"}, fixture, reviewer)
        assert workspaces.grade(reviewer, rubric, sandbox)
        assert fixture["files"]["output.txt"] == "original"
        workspaces.release(1)

    asyncio.run(play())


def test_only_due_updates_apply_and_next_role_starts_at_zero():
    workspaces = RoleWorkspaces()
    fixture = {
        "files": {"status.txt": "pending"}, "tools": ["advance_time"], "writable": ["status.txt"],
        "schedule": [
            {"at": 1, "path": "status.txt", "content": "confirmed"},
            {"at": 2, "path": "status.txt", "content": "sent"},
        ],
    }

    async def play():
        first = workspaces.start(1, fixture, Sandbox)
        assert "refused" in await workspaces.call("advance_time", {"tick": 1}, fixture, first, episode=1)
        assert await workspaces.call("advance_time", {"ticks": 1}, fixture, first, episode=1) == "Simulated time: 1"
        assert first.read_file("status.txt") == "confirmed"
        workspaces.release(1)
        reviewer = workspaces.start(1, fixture, Sandbox)
        assert reviewer.read_file("status.txt") == "pending"
        assert await workspaces.call("advance_time", {"ticks": 2}, fixture, reviewer, episode=1) == "Simulated time: 2"
        assert reviewer.read_file("status.txt") == "sent"
        workspaces.release(1)

    asyncio.run(play())


def test_frozen_search_returns_only_fixture_hits_and_has_no_filesystem_access():
    workspaces = RoleWorkspaces()
    fixture = {
        "files": {"queue.json": "[]"},
        "tools": ["search_catalog", "read_file", "write_file"],
        "writable": ["report.txt"],
        "search_documents": [
            {"id": "d1", "title": "Pressing current", "text": "Use tray K."},
            {"id": "d2", "title": "Pressing retired", "text": "Use tray L."},
        ],
    }

    async def play():
        session = workspaces.start(1, fixture, Sandbox)
        result = await workspaces.call("search_catalog", {"query": "CURRENT pressing"}, fixture, session, episode=1)
        assert "d1" in result and "Use tray K." in result
        assert "d2" not in result and "Use tray L." not in result
        assert "No matching" in await workspaces.call(
            "search_catalog", {"query": "missing"}, fixture, session, episode=1
        )
        assert "refused" in await workspaces.call(
            "search_catalog", {"query": "https://example.com"}, fixture, session, episode=1
        )
        assert "refused" in await workspaces.call("read_file", {"path": "d1"}, fixture, session, episode=1)
        assert session.files == {"queue.json": "[]"}
        workspaces.release(1)

    asyncio.run(play())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
