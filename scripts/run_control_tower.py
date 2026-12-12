"""Start the local API and dashboard together; Ctrl+C stops both children."""

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live-worker", action="store_true", help="Also run the hourly live shadow worker"
    )
    parser.add_argument(
        "--startup-timeout",
        type=float,
        default=120,
        help="Seconds allowed for API startup and replay artifact loading (default: 120)",
    )
    arguments = parser.parse_args()
    if arguments.startup_timeout <= 0:
        parser.error("--startup-timeout must be positive")
    root = Path(__file__).resolve().parents[1]
    children = []

    def stop(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    try:
        # Refuse to silently connect the dashboard to an unrelated existing process.
        import socket

        for port in (8000, 8501):
            with socket.socket() as probe:
                try:
                    probe.bind(("127.0.0.1", port))
                except OSError:
                    sys.exit(f"Port {port} is in use. Is the application already running?")
        children.append(
            subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "uvicorn",
                    "powercast.api.app:app",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    "8000",
                ],
                cwd=root,
            )
        )
        deadline = time.monotonic() + arguments.startup_timeout
        while time.monotonic() < deadline:
            if children[0].poll() is not None:
                raise RuntimeError("API process exited; inspect the log above")
            try:
                response = httpx.get("http://127.0.0.1:8000/health/application", timeout=1)
                if response.status_code == 200:
                    break
            except httpx.RequestError:
                pass
            time.sleep(0.25)
        else:
            raise RuntimeError("API not ready. Inspect the startup log and docs/control_tower.md.")
        children.append(
            subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "streamlit",
                    "run",
                    "src/powercast/dashboard/app.py",
                    "--server.address",
                    "127.0.0.1",
                    "--server.port",
                    "8501",
                    "--server.headless",
                    "true",
                ],
                cwd=root,
                env={**os.environ, "POWERCAST_API_URL": "http://127.0.0.1:8000"},
            )
        )
        print(
            "Control tower: http://127.0.0.1:8501 · API docs: http://127.0.0.1:8000/docs",
            flush=True,
        )
        if arguments.live_worker:
            import fcntl

            from powercast.v2.runtime import runtime_path

            runtime = runtime_path()
            runtime.mkdir(parents=True, exist_ok=True)
            with (runtime / "worker.lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    print("Existing live worker retained; no duplicate worker started", flush=True)
                else:
                    fcntl.flock(lock, fcntl.LOCK_UN)
                    children.append(
                        subprocess.Popen(
                            [sys.executable, "-m", "powercast.v2.cli", "worker"], cwd=root
                        )
                    )
        while all(child.poll() is None for child in children):
            time.sleep(0.5)
        raise RuntimeError("A service exited; stopping the other service")
    except KeyboardInterrupt:
        pass
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
        for child in children:
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


if __name__ == "__main__":
    main()
