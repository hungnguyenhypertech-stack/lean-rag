"""Lab 2 — top-k sweep: how many retrieved chunks should the LLM see?

Runs the full eval (`eval/run_eval.py`) once per `RETRIEVAL_TOP_K` value, each in its own process (settings
are read from the environment at start), then prints recall vs. answer quality vs. latency/cost per k.
A k whose report already exists (`eval/reports/*-lab2-topk<k>.json`) is reused unless `--rerun`.

    make lab2                       # k = 3,5,10,20
    make lab2 ARGS="--k 3,10 --rerun"
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
REPORTS = ROOT / "eval" / "reports"
OUT = ROOT / "labs" / "results" / "lab2_topk.json"

COLUMNS = [
    ("context_recall", "recall@k (in context)", "{:.3f}"),
    ("correctness", "correctness", "{:.3f}"),
    ("faithfulness", "faithfulness", "{:.3f}"),
    ("citation_validity", "cit. validity", "{:.3f}"),
    ("citation_coverage", "cit. coverage", "{:.3f}"),
    ("decline_accuracy", "not-in-docs declined", "{:.3f}"),
    ("false_decline_rate", "false declines", "{:.3f}"),
    ("context_chars", "context chars", "{:.0f}"),
    ("input_tokens_p50", "prompt tok p50", "{:.0f}"),
    ("input_tokens_max", "prompt tok max", "{:.0f}"),
    ("ttft_ms_p50", "TTFT p50 ms", "{:.0f}"),
    ("total_ms_p50", "total p50 ms", "{:.0f}"),
]


def latest_report(k: int) -> Path | None:
    files = sorted(REPORTS.glob(f"*-lab2-topk{k}.json"))
    return files[-1] if files else None


def run(k: int, extra: list[str]) -> Path:
    cmd = [sys.executable, "-m", "eval.run_eval", "--label", f"lab2-topk{k}", "--set", f"RETRIEVAL_TOP_K={k}", *extra]
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)
    path = latest_report(k)
    assert path is not None
    return path


def fmt(v: object, f: str) -> str:
    return "–" if v is None else f.format(v)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--k", default="3,5,10,20")
    p.add_argument("--rerun", action="store_true")
    p.add_argument("--reuse", action="append", default=[], metavar="K=REPORT.json",
                   help="use an existing full report for this k (e.g. the baseline run at the default k)")
    p.add_argument("extra", nargs="*", help="passed through to run_eval (after --)")
    args = p.parse_args()
    reuse = {int(k): Path(v) for k, _, v in (r.partition("=") for r in args.reuse)}
    rows = []
    for k in (int(x) for x in args.k.split(",")):
        path = reuse.get(k) or (None if args.rerun else latest_report(k))
        path = path or run(k, args.extra)
        s = json.loads(path.read_text(encoding="utf-8"))["summary"]
        rows.append({"k": k, "report": path.name, **{key: s.get(key) for key, _, _ in COLUMNS}})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    header = "| k | " + " | ".join(label for _, label, _ in COLUMNS) + " |"
    print("\n" + header + "\n|" + "---|" * (len(COLUMNS) + 1))
    for r in rows:
        print(f"| {r['k']} | " + " | ".join(fmt(r[key], f) for key, _, f in COLUMNS) + " |")
    print(f"\nsaved {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
