"""Lab 3 — chunking strategies on the eval set (+ task 3.8, chars-per-token calibration).

1. Calibration: embed every paragraph of the eval corpus one at a time through Ollama's native `/api/embed`,
   read the real token count (`prompt_eval_count`) and fit `tokens = chars / ratio + specials` per language.
2. Sweep: one retrieval-only eval per chunking config (each in its own process, settings via `--set`).
3. `--full name,name`: full evals (answers + judge) for the chosen configs.

    make lab3                                   # calibration + retrieval sweep
    make lab3 ARGS="--full heading-ctx,pc-384"  # + full runs
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).parent.parent
REPORTS = ROOT / "eval" / "reports"
RESULTS = ROOT / "labs" / "results"
sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.ingest.chunk.tokens import document_language  # noqa: E402
from eval.golden import load_corpus  # noqa: E402

CONFIGS: dict[str, dict[str, str]] = {
    "fixed-800c": {"CHUNK_STRATEGY": "fixed"},  # Phase 1 baseline
    "fixed-256t": {"CHUNK_STRATEGY": "fixed", "CHUNK_SIZE_TOKENS": "256"},
    "fixed-512t": {"CHUNK_STRATEGY": "fixed", "CHUNK_SIZE_TOKENS": "512"},
    "fixed-1024t": {"CHUNK_STRATEGY": "fixed", "CHUNK_SIZE_TOKENS": "1024"},
    "recursive-800c": {"CHUNK_STRATEGY": "recursive"},
    "heading-800c": {"CHUNK_STRATEGY": "auto"},
    "heading-ctx": {"CHUNK_STRATEGY": "auto", "CHUNK_CONTEXT_HEADER": "true"},
    "heading-ctx-256t": {"CHUNK_STRATEGY": "auto", "CHUNK_CONTEXT_HEADER": "true", "CHUNK_SIZE_TOKENS": "256"},
    "heading-notable": {"CHUNK_STRATEGY": "auto", "CHUNK_TABLE_HEADER": "false", "CHUNK_CONTEXT_HEADER": "true"},
    "pc-384": {"CHUNK_STRATEGY": "auto", "CHUNK_PARENT_CHILD": "true", "CHUNK_CONTEXT_HEADER": "true"},
    "pc-128-512-noctx": {"CHUNK_STRATEGY": "auto", "CHUNK_PARENT_CHILD": "true",
                         "CHUNK_CHILD_TOKENS": "128", "CHUNK_PARENT_TOKENS": "512"},
    "pc-256-768": {"CHUNK_STRATEGY": "auto", "CHUNK_PARENT_CHILD": "true", "CHUNK_CONTEXT_HEADER": "true",
                   "CHUNK_CHILD_TOKENS": "256", "CHUNK_PARENT_TOKENS": "768"},
    "pc-128-512": {"CHUNK_STRATEGY": "auto", "CHUNK_PARENT_CHILD": "true", "CHUNK_CONTEXT_HEADER": "true",
                   "CHUNK_CHILD_TOKENS": "128", "CHUNK_PARENT_TOKENS": "512"},
}  # fmt: skip

COLUMNS = [
    ("recall@1", "{:.3f}"), ("recall@5", "{:.3f}"), ("recall@10", "{:.3f}"), ("mrr", "{:.3f}"), ("ndcg@10", "{:.3f}"),
    ("context_recall", "{:.3f}"), ("context_chars", "{:.0f}"),
]  # fmt: skip
FULL_COLUMNS = [("correctness", "{:.3f}"), ("faithfulness", "{:.3f}"), ("citation_validity", "{:.3f}"),
                ("false_decline_rate", "{:.3f}"), ("ttft_ms_p50", "{:.0f}")]  # fmt: skip


# ---------------------------------------------------------------- 1. calibration


def _fit(points: list[tuple[int, int]]) -> tuple[float, float]:
    """Least squares tokens = a·chars + b → (chars per token = 1/a, specials = b)."""
    n = len(points)
    mx = sum(c for c, _ in points) / n
    my = sum(t for _, t in points) / n
    sxx = sum((c - mx) ** 2 for c, _ in points)
    a = sum((c - mx) * (t - my) for c, t in points) / sxx
    return 1 / a, my - a * mx


def calibrate() -> dict:
    s = Settings()
    base = s.embed.base_url.rstrip("/").removesuffix("/v1")
    paragraphs: dict[str, list[str]] = {"vi": [], "en": []}
    for text in load_corpus(ROOT / "eval" / "corpus").values():
        for para in re.split(r"\n\s*\n", text):
            para = para.strip()
            lang = document_language(para)
            if len(para) >= 40 and lang in paragraphs:
                paragraphs[lang].append(para)
    out: dict = {"embedder": s.embed.model, "endpoint": f"{base}/api/embed", "languages": {}}
    with httpx.Client(timeout=60) as c:
        for lang, paras in paragraphs.items():
            points = []
            for p in paras:
                r = c.post(f"{base}/api/embed", json={"model": s.embed.model, "input": p})
                r.raise_for_status()
                points.append((len(p), int(r.json()["prompt_eval_count"])))
            ratio, specials = _fit(points)
            naive = sum(ch for ch, _ in points) / sum(t for _, t in points)
            # WeKnora's estimator: only a–z count as Latin → accented Vietnamese is estimated at 4.0 chars/token
            weknora_est = sum(ch / 4.0 for ch, _ in points)
            real = sum(t for _, t in points)
            out["languages"][lang] = {
                "paragraphs": len(points), "chars": sum(ch for ch, _ in points), "tokens": real,
                "chars_per_token_fit": round(ratio, 3), "special_tokens_fit": round(specials, 2),
                "chars_per_token_mean": round(naive, 3),
                "weknora_estimate_tokens": round(weknora_est), "weknora_underestimate": round(1 - weknora_est / real, 3),
            }  # fmt: skip
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "lab3_calibration.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    return out


# ---------------------------------------------------------------- 2./3. sweeps


def run_eval(name: str, full: bool, extra: list[str]) -> dict:
    label = f"lab3-{name}{'-full' if full else ''}"
    cmd = [sys.executable, "-m", "eval.run_eval", "--quiet", "--label", label]
    if not full:
        cmd.append("--retrieval-only")
    for k, v in CONFIGS[name].items():
        cmd += ["--set", f"{k}={v}"]
    print("$", " ".join(cmd[2:]), flush=True)
    subprocess.run([*cmd, *extra], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    path = sorted(REPORTS.glob(f"*-{label}.json"))[-1]
    rep = json.loads(path.read_text(encoding="utf-8"))
    return {"name": name, "report": path.name, "chunks": rep["meta"]["kb"]["chunks"], **rep["summary"]}


def table(rows: list[dict], cols: list[tuple[str, str]]) -> str:
    head = "| config | chunks | " + " | ".join(k for k, _ in cols) + " |\n|" + "---|" * (len(cols) + 2)
    lines = [head]
    for r in rows:
        cells = " | ".join("–" if r.get(k) is None else f.format(r[k]) for k, f in cols)
        lines.append(f"| {r['name']} | {r['chunks']} | {cells} |")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--configs", default=",".join(CONFIGS), help="comma-separated config names")
    p.add_argument("--full", default="", help="configs to also run with generation + judge")
    p.add_argument("--skip-calibration", action="store_true")
    p.add_argument("--skip-sweep", action="store_true")
    p.add_argument("extra", nargs="*", help="passed through to run_eval (after --)")
    args = p.parse_args()

    if not args.skip_calibration:
        cal = calibrate()
        print("\nchars per token (fit) on", cal["embedder"])
        for lang, v in cal["languages"].items():
            print(f"  {lang}: {v['chars_per_token_fit']} (mean {v['chars_per_token_mean']}, {v['paragraphs']} paragraphs);"
                  f" WeKnora-style estimate undercounts by {v['weknora_underestimate']:.0%}")  # fmt: skip
    results: dict = {}
    if not args.skip_sweep:
        rows = [run_eval(n.strip(), False, args.extra) for n in args.configs.split(",") if n.strip()]
        results["retrieval"] = rows
        print("\n" + table(rows, COLUMNS))
    full = [n.strip() for n in args.full.split(",") if n.strip()]
    if full:
        rows = [run_eval(n, True, args.extra) for n in full]
        results["full"] = rows
        print("\n" + table(rows, COLUMNS[:3] + FULL_COLUMNS))
    if results:
        out = RESULTS / "lab3_sweep.json"
        prev = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
        for key, rows in results.items():  # merge by config name: a partial sweep keeps the other rows
            merged = {r["name"]: r for r in prev.get(key, [])}
            merged.update({r["name"]: r for r in rows})
            prev[key] = list(merged.values())
        out.write_text(json.dumps(prev, indent=1, default=str), encoding="utf-8")
        print(f"\nsaved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
