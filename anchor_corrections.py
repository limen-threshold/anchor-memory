"""anchor_corrections.py — correction notes that travel with recalled memories (v1.35).

When someone corrects something ("no, it was Tuesday, not Monday"), the correction is stored as
its own memory — but the memory that said "Monday" is still in the store and still gets recalled,
looking exactly as confident as before. Rewriting or hiding that memory automatically is worse:
a matcher deciding *which* memory was wrong is often wrong itself (measured in the house this
release was ported from: about half of the automatically attached corrections landed on the wrong
memory), and then a correct memory is altered or hidden.

So the machine does not decide who was wrong. It only remembers *proximity*:

1. A memory stored with ``tag="correction"`` is linked, in a side table, to the few memories stored
   shortly before it (same ``entity`` when it has one; otherwise by time alone) — at most
   ``MAX_LINKS`` within ``WINDOW_MIN`` minutes. Nothing about those memories changes: not their
   text, not their vectors, not their rank.
2. When one of them is recalled, it carries a short note — "a correction was recorded shortly after
   this one: «…»" — marked as relayed by the machine, not a verdict. The reader (the AI) decides.
3. A link that turns out to be unrelated can be revoked (``revoked=1``; never deleted). The cost of
   a wrong link is one extra line under one memory.

Zero model. Off switch: ``ANCHOR_CORRECTION_NOTES=0`` (no linking, no notes).
"""
from __future__ import annotations

import os
from datetime import datetime

WINDOW_MIN = int(os.getenv("ANCHOR_CORRECTION_WINDOW_MIN", "90"))
MAX_LINKS = int(os.getenv("ANCHOR_CORRECTION_MAX_LINKS", "5"))
PER_MEMORY = 2
QUOTE_CHARS = 160
MARK = "〔correction note — relayed by the machine, not a verdict〕"

_DDL = """CREATE TABLE IF NOT EXISTS correction_links (
    memory_id     TEXT NOT NULL,
    correction_id TEXT NOT NULL,
    quote         TEXT,
    created_at    TEXT,
    revoked       INTEGER DEFAULT 0,
    PRIMARY KEY (memory_id, correction_id)
)"""

TOOL_DEFS = [{
    "name": "revoke_correction_note",
    "description": ("A recalled memory carried a correction note that has nothing to do with it (the machine links a "
                    "correction to whatever was stored shortly before it, so some links are wrong). Remove that note "
                    "from that memory. Nothing is deleted; the link is marked revoked."),
    "inputSchema": {"type": "object", "properties": {
        "memory_id": {"type": "string", "description": "the memory that carried the note"},
        "correction_id": {"type": "string", "description": "the correction named in the note"},
    }, "required": ["memory_id", "correction_id"]},
}]
TOOL_NAMES = {t["name"] for t in TOOL_DEFS}


def enabled() -> bool:
    return os.getenv("ANCHOR_CORRECTION_NOTES", "1").strip().lower() not in ("0", "off", "false", "no")


def _ensure(db) -> None:
    with db._conn() as c:
        c.execute(_DDL)
        c.execute("CREATE INDEX IF NOT EXISTS idx_corrlinks_mem ON correction_links(memory_id)")
        c.commit()


def _ts(s):
    from anchor_guards import parse_ts_naive
    return parse_ts_naive(s) if s else None


def link_recent(db, correction_id: str, quote: str, entity: str = None, entity_of=None) -> list:
    """Link ``correction_id`` to the memories stored within WINDOW_MIN minutes before it.
    ``entity_of(ids) -> {id: entity}`` lets the caller restrict to the same entity (the entity lives in
    the vector store's metadata). Returns the linked ids. Never raises."""
    if not enabled() or not correction_id:
        return []
    quote = " ".join((quote or "").split())[:QUOTE_CHARS]
    if not quote:
        return []
    try:
        _ensure(db)
        with db._conn() as c:
            row = c.execute("SELECT timestamp FROM memories WHERE memory_id=?", (correction_id,)).fetchone()
            t0 = _ts(row["timestamp"]) if row else None
            if t0 is None:
                return []
            from datetime import timedelta
            lo = (t0 - timedelta(minutes=WINDOW_MIN)).isoformat()
            rows = c.execute("SELECT memory_id, timestamp, tag FROM memories WHERE memory_id != ? "
                             "AND timestamp >= ? AND timestamp <= ? ORDER BY timestamp DESC LIMIT 50",
                             (correction_id, lo[:19], row["timestamp"])).fetchall()
        cand = [(r["memory_id"], r["timestamp"]) for r in rows
                if (r["tag"] or "") != "correction" and (_ts(r["timestamp"]) or t0) <= t0]
        if entity and entity_of and cand:
            ents = entity_of([m for m, _ in cand]) or {}
            cand = [(m, t) for m, t in cand if ents.get(m) == entity]
        picked = [m for m, _ in cand[:MAX_LINKS]]
        if picked:
            now = datetime.now().isoformat(timespec="seconds")
            with db._conn() as c:
                for mid in picked:
                    c.execute("INSERT OR IGNORE INTO correction_links (memory_id, correction_id, quote, created_at) "
                              "VALUES (?,?,?,?)", (mid, correction_id, quote, now))
                c.commit()
        return picked
    except Exception as e:
        import sys
        print(f"[anchor_corrections] link skipped (non-fatal): {type(e).__name__}: {e}", file=sys.stderr)
        return []


def notes_for(db, memory_ids: list) -> dict:
    """{memory_id: [note line, …]} for the given ids (at most PER_MEMORY each, newest first)."""
    ids = [m for m in dict.fromkeys(memory_ids or []) if m]
    if not enabled() or not ids:
        return {}
    out = {}
    try:
        _ensure(db)
        with db._conn() as c:
            for i in range(0, len(ids), 400):
                chunk = ids[i:i + 400]
                for r in c.execute(
                        f"SELECT memory_id, correction_id, quote FROM correction_links WHERE COALESCE(revoked,0)=0 "
                        f"AND memory_id IN ({','.join('?' * len(chunk))}) ORDER BY created_at DESC", chunk):
                    lines = out.setdefault(r["memory_id"], [])
                    if len(lines) < PER_MEMORY:
                        lines.append(f"a correction was recorded shortly after this one ({r['correction_id']}): «{r['quote']}»")
    except Exception:
        return {}
    return out


def render(lines: list) -> str:
    return MARK + "\n" + "\n".join("· " + ln for ln in lines) if lines else ""


def revoke(db, memory_id: str, correction_id: str) -> bool:
    _ensure(db)
    with db._conn() as c:
        n = c.execute("UPDATE correction_links SET revoked=1 WHERE memory_id=? AND correction_id=?",
                      (memory_id, correction_id)).rowcount
        c.commit()
    return n > 0


def handle(db, name: str, args: dict) -> dict:
    args = args or {}
    if name == "revoke_correction_note":
        ok = revoke(db, str(args.get("memory_id") or ""), str(args.get("correction_id") or ""))
        return {"revoked": ok, "note": "removed from that memory (kept on record as revoked)" if ok else "no such note on that memory"}
    return {"error": f"unknown tool {name}"}


if __name__ == "__main__":
    import argparse
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from anchor_db import AnchorDB
    ap = argparse.ArgumentParser(description="Anchor correction notes: list or revoke links")
    ap.add_argument("--db-path", default="./anchor_data")
    ap.add_argument("--list", metavar="MEMORY_ID")
    ap.add_argument("--revoke", nargs=2, metavar=("MEMORY_ID", "CORRECTION_ID"))
    a = ap.parse_args()
    db = AnchorDB(os.path.join(a.db_path, "memories.db"))
    if a.list:
        print("\n".join(notes_for(db, [a.list]).get(a.list, [])) or "(no notes)")
    elif a.revoke:
        print("revoked" if revoke(db, *a.revoke) else "no such link")
