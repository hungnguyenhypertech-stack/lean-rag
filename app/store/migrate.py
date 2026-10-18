"""Tiny migration runner: applies `migrations/NNNN_*.sql` in order, each in its own
transaction, recording applied versions in `schema_migrations`. Idempotent.

Usage: `python -m app.store.migrate`
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

import asyncpg

log = logging.getLogger(__name__)

MIGRATIONS_DIR = Path(__file__).parent / "migrations"


def discover() -> list[tuple[str, Path]]:
    files = sorted(MIGRATIONS_DIR.glob("[0-9][0-9][0-9][0-9]_*.sql"))
    return [(f.name.split("_", 1)[0], f) for f in files]


async def migrate(dsn: str) -> list[str]:
    conn = await asyncpg.connect(dsn)
    applied_now: list[str] = []
    try:
        # Serialize concurrent runners (app + worker starting together).
        await conn.execute("SELECT pg_advisory_lock(727274)")
        await conn.execute(
            "CREATE TABLE IF NOT EXISTS schema_migrations ("
            " version text PRIMARY KEY, name text NOT NULL, applied_at timestamptz NOT NULL DEFAULT now())"
        )
        done = {r["version"] for r in await conn.fetch("SELECT version FROM schema_migrations")}
        for version, path in discover():
            if version in done:
                continue
            async with conn.transaction():
                await conn.execute(path.read_text(encoding="utf-8"))
                await conn.execute(
                    "INSERT INTO schema_migrations (version, name) VALUES ($1, $2)", version, path.name
                )
            applied_now.append(path.name)
            log.info("applied migration %s", path.name)
    finally:
        await conn.execute("SELECT pg_advisory_unlock(727274)")
        await conn.close()
    return applied_now


def main() -> None:
    from app.config import get_settings

    applied = asyncio.run(migrate(get_settings().database_url))
    print("applied: " + ", ".join(applied) if applied else "schema up to date")


if __name__ == "__main__":
    main()
