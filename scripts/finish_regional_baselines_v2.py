"""Use the second fit slot after the currently running classical study exits."""

import argparse
import json
import os
import time

from powercast.data.manifest import write_json_atomic
from powercast.v2.protocol import ROOT, stamp
from powercast.v2.study import classical_benchmark, evaluate_spec
from powercast.v2.weather import matched_weather_study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-pid", type=int)
    args = parser.parse_args()
    if args.wait_pid:
        while True:
            try:
                os.kill(args.wait_pid, 0)
            except ProcessLookupError:
                break
            time.sleep(20)
    classical_benchmark()
    candidates = [
        {"name": "weekly_naive", "specification": {"family": "weekly_naive"}},
        *json.loads((ROOT / "ridge_finalists.json").read_text()),
    ]
    for candidate in candidates:
        if not (ROOT / "predictions" / candidate["name"] / "manifest.json").exists():
            print(candidate["name"], flush=True)
            evaluate_spec(candidate["specification"], range(1, 25), save_as=candidate["name"])
    matched_weather_study()
    write_json_atomic({"completed_at": stamp()}, ROOT / "baselines_complete.json")


if __name__ == "__main__":
    main()
