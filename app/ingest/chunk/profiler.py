"""Profiler (task 3.1, port of WeKnora `chunker/profiler.go` + `SelectStrategy`): one cheap pass that
decides which tiers to try, best first. The last tier (`fixed`) always produces chunks."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from app.ingest.chunk.structure import Structure


@dataclass
class DocProfile:
    total_chars: int = 0
    total_lines: int = 0
    heading_counts: dict[int, int] = field(default_factory=dict)  # level → count
    heading_total: int = 0
    plain_headings: bool = False  # headings are ALL-CAPS lines, not Markdown
    tables: int = 0
    table_chars: int = 0
    code_ratio: float = 0.0
    lang: str = "en"

    @property
    def heading_density(self) -> float:
        return self.heading_total / self.total_lines if self.total_lines else 0.0

    def dominant_level(self) -> int:
        """Lowest level with ≥ 3 headings (the document's backbone), else the deepest level present."""
        if not self.heading_total:
            return 0
        for level in range(1, 7):
            if self.heading_counts.get(level, 0) >= 3:
                return level
        return max(self.heading_counts)

    def as_dict(self) -> dict:
        d = asdict(self)
        d["heading_density"] = round(self.heading_density, 4)
        d["dominant_level"] = self.dominant_level()
        return d


def profile(text: str, structure: Structure, lang: str) -> DocProfile:
    p = DocProfile(total_chars=len(text), total_lines=len(structure.lines), lang=lang)
    for h in structure.headings:
        p.heading_counts[h.level] = p.heading_counts.get(h.level, 0) + 1
    p.heading_total = len(structure.headings)
    p.plain_headings = any(h.plain for h in structure.headings)
    p.tables = len(structure.tables)
    p.table_chars = sum(t.end - t.start for t in structure.tables)
    p.code_ratio = round(structure.code_chars / len(text), 4) if text else 0.0
    return p


def select_tiers(p: DocProfile, strategy: str) -> list[str]:
    if strategy == "fixed":
        return ["fixed"]
    if strategy == "recursive":
        return ["recursive", "fixed"]
    if strategy == "heading":
        return ["heading", "recursive", "fixed"]
    # auto: heading-aware only when the document has a real heading backbone (WeKnora: ≥ 3 headings, density > 0.5%)
    chain = []
    if p.heading_total >= 3 and p.heading_density > 0.005:
        chain.append("heading")
    return [*chain, "recursive", "fixed"]
