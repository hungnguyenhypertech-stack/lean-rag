"""Aggregate per-item eval records into a scorecard, render it (markdown + console), diff two runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from eval.metrics import K_VALUES, mean, percentile

RETRIEVAL_KEYS = [*(f"recall@{k}" for k in K_VALUES), "hit@5", "precision@5", "mrr", "ndcg@10", "doc_recall@5", "context_recall", "context_chars"]

# Gate metrics (harness rule 1) and the drop that counts as a regression. Retrieval is deterministic for a
# fixed config; LLM-judged metrics get a small noise allowance.
GATES = {"recall@10": 0.001, "faithfulness": 0.02, "citation_validity": 0.0}

# (key, label, higher_is_better, format)
SUMMARY_ROWS: list[tuple[str, str, bool | None, str]] = [
    ("recall@1", "recall@1", True, "{:.3f}"),
    ("recall@3", "recall@3", True, "{:.3f}"),
    ("recall@5", "recall@5", True, "{:.3f}"),
    ("recall@10", "recall@10 ⛳", True, "{:.3f}"),
    ("recall@20", "recall@20", True, "{:.3f}"),
    ("mrr", "MRR", True, "{:.3f}"),
    ("ndcg@10", "nDCG@10", True, "{:.3f}"),
    ("precision@5", "precision@5", True, "{:.3f}"),
    ("doc_recall@5", "doc recall@5", True, "{:.3f}"),
    ("context_recall", "context recall (top_k sent to LLM)", True, "{:.3f}"),
    ("context_chars", "context chars / question", None, "{:.0f}"),
    ("search_ms_p50", "retrieval ms p50", False, "{:.0f}"),
    ("correctness", "answer correctness (judge)", True, "{:.3f}"),
    ("faithfulness", "faithfulness (judge) ⛳", True, "{:.3f}"),
    ("citation_validity", "citation validity (raw output) ⛳", True, "{:.3f}"),
    ("citation_coverage", "citation coverage", True, "{:.3f}"),
    ("uncited_answer_rate", "answers without any citation", False, "{:.3f}"),
    ("decline_accuracy", "not-in-docs correctly declined", True, "{:.3f}"),
    ("is_fallback_rate", "not-in-docs with is_fallback=true", True, "{:.3f}"),
    ("false_decline_rate", "answerable but declined", False, "{:.3f}"),
    ("input_tokens_p50", "prompt tokens p50", None, "{:.0f}"),
    ("input_tokens_max", "prompt tokens max", None, "{:.0f}"),
    ("ttft_ms_p50", "TTFT ms p50", False, "{:.0f}"),
    ("ttft_ms_p95", "TTFT ms p95", False, "{:.0f}"),
    ("total_ms_p50", "total ms p50", False, "{:.0f}"),
    ("total_ms_p95", "total ms p95", False, "{:.0f}"),
]


def _scores(records: list[dict[str, Any]]) -> list[dict[str, float]]:
    return [r["retrieval"]["scores"] for r in records if r["retrieval"].get("scores")]


def _gen(records: list[dict[str, Any]]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    return [(r, r["generation"]) for r in records if r.get("generation") and "error" not in r["generation"]]


def _judged(gens: list[tuple[dict, dict]], key: str) -> list[float]:
    return [g[key]["score"] for _, g in gens if g.get(key) and g[key].get("score") is not None]


def summarize_group(records: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"n": len(records)}
    scores = _scores(records)
    out["n_retrieval"] = len(scores)
    for key in RETRIEVAL_KEYS:
        out[key] = mean(s[key] for s in scores)
    out["search_ms_p50"] = percentile((r["retrieval"]["ms"] for r in records), 50)

    gens = _gen(records)
    out["n_generated"] = len(gens)
    out["errors"] = sum(1 for r in records if r.get("generation") and "error" in r["generation"])
    if not gens:
        return out
    answered = [(r, g) for r, g in gens if not g["is_fallback"]]
    out["correctness"] = mean(_judged(gens, "correctness"))
    out["faithfulness"] = mean(_judged(gens, "faithfulness"))
    out["judge_errors"] = sum(1 for _, g in gens for k in ("correctness", "faithfulness") if g.get(k, {}).get("error"))
    out["citation_validity"] = mean(1.0 if g["citation_valid"] else 0.0 for _, g in answered) if answered else None
    out["invalid_markers"] = sum(len(g.get("invalid_markers", [])) for _, g in answered)
    out["citation_coverage"] = mean(g.get("citation_coverage") for _, g in answered)
    substantive = [(r, g) for r, g in answered if not g["declined"]]
    out["uncited_answer_rate"] = mean(0.0 if g["cited"] else 1.0 for _, g in substantive) if substantive else None
    nid = [(r, g) for r, g in gens if r["type"] == "not_in_docs"]
    ans = [(r, g) for r, g in gens if r["type"] == "answerable"]
    out["decline_accuracy"] = mean(1.0 if g["declined"] else 0.0 for _, g in nid) if nid else None
    out["is_fallback_rate"] = mean(1.0 if g["is_fallback"] else 0.0 for _, g in nid) if nid else None
    out["false_decline_rate"] = mean(1.0 if g["declined"] else 0.0 for _, g in ans) if ans else None
    out["input_tokens_p50"] = percentile((g.get("input_tokens") for _, g in answered), 50)
    out["input_tokens_max"] = max((g["input_tokens"] for _, g in answered if g.get("input_tokens")), default=None)
    for key in ("ttft_ms", "total_ms"):
        vals = [g.get(key) for _, g in answered]
        out[f"{key}_p50"] = percentile(vals, 50)
        out[f"{key}_p95"] = percentile(vals, 95)
    stages = sorted({s for _, g in gens for s in g.get("stage_ms", {})})
    out["stage_ms_p50"] = {s: percentile((g["stage_ms"].get(s) for _, g in gens), 50) for s in stages}
    return out


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    out = summarize_group(records)
    groups = sorted({g for r in records for g in r["groups"]})
    out["groups"] = {g: summarize_group([r for r in records if g in r["groups"]]) for g in groups}
    return out


# ---------------------------------------------------------------- compare


def load_baseline(spec: str, out_dir: Path) -> dict[str, Any] | None:
    if spec == "latest":
        files = sorted(out_dir.glob("*.json"))
        return json.loads(files[-1].read_text(encoding="utf-8")) if files else None
    return json.loads(Path(spec).read_text(encoding="utf-8"))


def regressions(before: dict[str, Any], after: dict[str, Any]) -> list[str]:
    out = []
    for key, tol in GATES.items():
        b, a = before.get(key), after.get(key)
        if b is not None and a is not None and a < b - tol:
            out.append(f"{key} {b:.3f} → {a:.3f}")
    return out


def _fmt(v: Any, fmt: str) -> str:
    return "–" if v is None else fmt.format(v)


def _delta(b: Any, a: Any, better: bool | None, fmt: str) -> str:
    if b is None or a is None:
        return ""
    d = a - b
    if abs(d) < 1e-9:
        return "="
    sign = "+" if d > 0 else ""
    mark = "" if better is None else (" ✅" if (d > 0) == better else " 🔻")
    return f"{sign}{fmt.format(d)}{mark}"


# ---------------------------------------------------------------- render


def _config_lines(meta: dict[str, Any]) -> list[str]:
    cfg = meta["config"]
    chunk = ", ".join(f"{k}={v}" for k, v in cfg["chunk"].items())
    return [
        f"- **run**: `{meta['label']}` · {meta['timestamp']} · git `{meta['git']}` · mode `{meta['mode']}` · {meta['items']} items · {meta['duration_s']} s",
        f"- **models**: LLM `{cfg['llm']}` · judge `{cfg['judge']}` · embeddings `{cfg['embed']}` ({meta['kb']['embedding_dim']}-d)",
        f"- **retrieval**: top_k={cfg['retrieval_top_k']} · candidate_pool={cfg['candidate_pool']} · min_score={cfg['min_score']} · rewrite_for_kb={cfg['rewrite_for_kb']} · rerank={cfg['rerank']}",
        f"- **chunking**: {chunk} · KB `{meta['kb']['name']}` = {meta['kb']['chunks']} chunks{' (cached)' if meta['kb']['reused'] else ''}",
        f"- **data**: golden `{meta['golden']['sha256']}` · corpus {meta['corpus']['docs']} docs `{meta['corpus']['sha256']}`"
        + (f" · overrides `{meta['overrides']}`" if meta["overrides"] else ""),
    ]


def render_markdown(result: dict[str, Any], baseline: dict[str, Any] | None) -> str:
    meta, s, items = result["meta"], result["summary"], result["items"]
    lines = [f"# Eval report — {meta['label']}", "", *_config_lines(meta), ""]
    lines += ["## Scorecard", ""]
    if baseline:
        bm = baseline["meta"]
        lines += [f"Compared with `{bm['label']}` ({bm['timestamp']}, git `{bm['git']}`).", ""]
        lines += ["| metric | before | after | Δ |", "|---|---|---|---|"]
        for key, label, better, fmt in SUMMARY_ROWS:
            b, a = baseline["summary"].get(key), s.get(key)
            if a is None and b is None:
                continue
            lines.append(f"| {label} | {_fmt(b, fmt)} | {_fmt(a, fmt)} | {_delta(b, a, better, fmt)} |")
        regs = regressions(baseline["summary"], s)
        lines += ["", f"**Gate:** {'❌ regression — ' + ', '.join(regs) if regs else '✅ no regression on recall@10, faithfulness, citation validity'}"]
    else:
        lines += ["| metric | value |", "|---|---|"]
        for key, label, _, fmt in SUMMARY_ROWS:
            if s.get(key) is not None:
                lines.append(f"| {label} | {_fmt(s[key], fmt)} |")
    lines += [
        "",
        f"n = {s['n']} items · {s['n_retrieval']} with evidence · {s.get('n_generated', 0)} answered"
        + (f" · {s['errors']} errors" if s.get("errors") else "")
        + (f" · {s['judge_errors']} judge errors (left out of the means)" if s.get("judge_errors") else "")
        + (f" · {s['invalid_markers']} invalid [n] markers" if s.get("invalid_markers") else ""),
    ]
    if s.get("stage_ms_p50"):
        lines += ["", "Stage latency p50 (ms): " + " · ".join(f"{k} {_fmt(v, '{:.0f}')}" for k, v in s["stage_ms_p50"].items())]

    lines += ["", "## Breakdown", "", "| group | n | recall@5 | recall@10 | MRR | correctness | faithfulness | declined ok |", "|---|---|---|---|---|---|---|---|"]
    for g, gs in s["groups"].items():
        lines.append(
            f"| {g} | {gs['n']} | {_fmt(gs['recall@5'], '{:.2f}')} | {_fmt(gs['recall@10'], '{:.2f}')} | {_fmt(gs['mrr'], '{:.2f}')}"
            f" | {_fmt(gs.get('correctness'), '{:.2f}')} | {_fmt(gs.get('faithfulness'), '{:.2f}')} | {_fmt(gs.get('decline_accuracy'), '{:.2f}')} |"
        )

    misses = [r for r in items if r["retrieval"].get("scores") and r["retrieval"]["scores"]["recall@5"] < 1]
    lines += ["", f"## Retrieval misses (recall@5 < 1): {len(misses)}", ""]
    if misses:
        lines += ["| id | question | recall@5 | recall@20 | top-3 (doc#chunk, ✓ = relevant) |", "|---|---|---|---|---|"]
        for r in misses:
            sc = r["retrieval"]["scores"]
            top = ", ".join(f"{t['doc'].split('.')[0]}#{t['chunk_index']}{'✓' if t['relevant'] else ''}" for t in r["retrieval"]["top"][:3])
            lines.append(f"| {r['id']} | {_cell(r['question'])} | {sc['recall@5']:.2f} | {sc['recall@20']:.2f} | {top} |")

    gens = [(r, r["generation"]) for r in items if r.get("generation")]
    problems = []
    for r, g in gens:
        if "error" in g:
            problems.append((r["id"], "error", g["error"]))
            continue
        if r["type"] == "not_in_docs" and not g["declined"]:
            problems.append((r["id"], "answered a not-in-docs question", g["answer"][:200]))
        if r["type"] == "answerable" and g["declined"]:
            problems.append((r["id"], "declined an answerable question", g["answer"][:200]))
        if g.get("invalid_markers"):
            problems.append((r["id"], f"invalid markers {g['invalid_markers']} (of {g['n_refs']} sources)", ""))
        c = g.get("correctness") or {}
        if c.get("score") is not None and c["score"] < 1 and c.get("verdict") != "declined":
            problems.append((r["id"], f"correctness {c.get('verdict')}", c.get("reason", "")))
        f = g.get("faithfulness") or {}
        if f.get("unsupported"):
            problems.append((r["id"], f"faithfulness {f['score']:.2f}", "unsupported: " + "; ".join(f["unsupported"][:3])))
    if gens:
        lines += ["", f"## Generation issues: {len(problems)}", ""]
        if problems:
            lines += ["| id | issue | detail |", "|---|---|---|"]
            lines += [f"| {i} | {_cell(k)} | {_cell(d)} |" for i, k, d in problems]
    return "\n".join(lines) + "\n"


def _cell(text: str) -> str:
    return " ".join(str(text).split()).replace("|", "\\|")


def console_summary(result: dict[str, Any], baseline: dict[str, Any] | None) -> str:
    s = result["summary"]
    rows = []
    for key, label, better, fmt in SUMMARY_ROWS:
        a = s.get(key)
        b = baseline["summary"].get(key) if baseline else None
        if a is None and b is None:
            continue
        row = f"  {label:<40} {_fmt(a, fmt):>8}"
        if baseline:
            row += f"   (before {_fmt(b, fmt):>8}  {_delta(b, a, better, fmt)})"
        rows.append(row)
    return f"\n== eval: {result['meta']['label']} ({s['n']} items) ==\n" + "\n".join(rows)


def write(result: dict[str, Any], out_dir: Path, baseline: dict[str, Any] | None) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = result["meta"]["timestamp"].replace(":", "").replace("-", "").replace("T", "-")
    safe_label = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in result["meta"]["label"])[:60]
    base = out_dir / f"{stamp}-{safe_label}"
    json_path, md_path = base.with_suffix(".json"), base.with_suffix(".md")
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    md_path.write_text(render_markdown(result, baseline), encoding="utf-8")
    return json_path, md_path
