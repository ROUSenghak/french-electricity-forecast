"""Launcher ownership, graceful shutdown, and duplicate-worker protection."""

import importlib.util
import signal
import socket
import sys
from types import SimpleNamespace

import pytest


@pytest.fixture
def launcher(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location("tower_launcher", "scripts/run_control_tower.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class Probe:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def bind(self, address):
            pass

    monkeypatch.setattr(socket, "socket", lambda *a, **k: Probe())
    monkeypatch.setattr(module.httpx, "get", lambda url, **kwargs: SimpleNamespace(status_code=200))
    handlers = {}
    monkeypatch.setattr(
        module.signal, "signal", lambda kind, callback: handlers.update({kind: callback})
    )
    children = []

    class Child:
        def __init__(self, command, **kwargs):
            self.command = command
            self.stopped = False
            self.waited = False
            children.append(self)

        def poll(self):
            if len(children) == 2 and not any(c.stopped for c in children) and not self.waited:
                self.waited = True
                handlers[signal.SIGTERM](signal.SIGTERM, None)
            return 0 if self.stopped else None

        def terminate(self):
            self.stopped = True

        def wait(self, **kwargs):
            self.waited = True

    monkeypatch.setattr(module.subprocess, "Popen", Child)
    monkeypatch.setattr("powercast.v2.runtime.runtime_path", lambda: tmp_path)
    return module, children


def test_sigterm_stops_owned_api_and_ui(launcher, monkeypatch):
    module, children = launcher
    monkeypatch.setattr(sys, "argv", ["run_control_tower.py"])
    module.main()
    assert len(children) == 2
    assert all(c.stopped for c in children)


def test_existing_worker_is_not_started_or_stopped(launcher, monkeypatch, tmp_path):
    import fcntl

    module, children = launcher
    monkeypatch.setattr(sys, "argv", ["run_control_tower.py", "--live-worker"])
    with (tmp_path / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        module.main()
    assert len(children) == 2
    assert all("powercast.v2.cli" not in c.command for c in children)
