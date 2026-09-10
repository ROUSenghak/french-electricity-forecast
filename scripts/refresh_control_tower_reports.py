"""Refresh operating reports independently of training; one reporter per destination."""

import argparse
import fcntl
import signal
import time

from powercast.v2.protocol import REPORTS, ROOT
from powercast.v2.reporting import refresh_reports
from powercast.v2.runtime import runtime_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    REPORTS.mkdir(parents=True, exist_ok=True)
    stopped = False

    def stop(signum, frame):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    with (REPORTS / ".reporter.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while not stopped:
            refresh_reports(ROOT, REPORTS, runtime_path())
            if args.once:
                return
            for _ in range(30):
                if stopped:
                    break
                time.sleep(1)


if __name__ == "__main__":
    main()
