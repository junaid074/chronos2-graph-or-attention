"""Shared helpers for the scripts: load the saved REPORT_VALUES files (no GPU, no Chronos-2 needed)."""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(rel):
    with open(os.path.join(ROOT, rel)) as f:
        return json.load(f)


def test_files():
    return load("results/test/REPORT_VALUES_test571.json"), load("results/test/routeB/REPORT_VALUES_routeB_test.json")


def routeb_table(rb):
    """{(method, data): row} from a Route B report."""
    return {(r["method"], r["data"]): r for r in rb["table"]}


def sig(ci):
    return ci[0] > 0 or ci[1] < 0
