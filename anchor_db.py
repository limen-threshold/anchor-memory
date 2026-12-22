"""
Anchor Memory System — SQLite layer for graph-structured memory.

Handles: memory storage, tiered decay, synaptic edges (Hebbian learning),
emotion scoring, citation tracking, and graph operations.
"""

import sqlite3
import os
import sys
from datetime import datetime, timedelta


# v1.21: tokens the keyword lane ignores (English + Chinese function words, the
# question scaffolding of a chat message). Not exhaustive on purpose — it only has
# to stop the words that appear in nearly every message and therefore match
# nearly every memory. Per-instance override: ``db.keyword_stopwords = {...}``.
DEFAULT_KEYWORD_STOPWORDS = frozenset("""
a an the i me my we our you your he him his she her it its they them their this that these those
what which who whom when where why how is are was were be been being am do does did done have has had
will would shall should can could may might must of in on at to for from by with about as into like
through after before between during without within along across over under again further then once
here there all any both each few more most other some such no nor not only own same so than too very
just also still even much many well way thing things something anything nothing one two first last
remember recall mention mentioned told tell said say ask asked earlier before previously conversation
我 你 他 她 它 我们 你们 他们 她们 的 了 是 在 有 和 与 跟 也 都 就 还 又 很 太 不 没 没有 吗 呢 吧 啊 哦 嗯
什么 怎么 怎样 为什么 哪 哪里 哪个 谁 几 多少 这 那 这个 那个 这些 那些 这样 那样 这里 那里 一个 一下 一点
可以 能 会 要 想 觉得 知道 记得 记不记得 还记得 说 说过 告诉 问 提到 之前 以前 刚才 现在 今天 昨天 明天 时候
因为 所以 但是 不过 如果 虽然 然后 而且 或者 还是 就是 不是 已经 一直 一起 自己 东西 事情 问题 感觉 应该 可能 真的 其实
""".split())


_LIKE = "text LIKE ? ESCAPE '\\'"


def _like_pat(v: str) -> str:
    """v1.34: LIKE pattern for a literal substring — % and _ in a keyword are matched as themselves
    (before, `api_key` matched `api-key`, `apiXkey`, …, so its document frequency was wrong)."""
    v = (v or "").replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{v}%"


def _clean_groups(groups) -> list:
    """Drop empty variants and empty groups (a [[]] group would otherwise produce invalid SQL)."""
    out = []
    for g in groups or []:
        g = [v for v in (g or []) if v and str(v).strip()]
        if g:
            out.append(g)
    return out


def _HAS_CJK(text) -> bool:
    """True if the string contains a CJK ideograph or kana/hangul (v1.34)."""
    return any("\u3040" <= ch <= "\u30ff" or "\u3400" <= ch <= "\u9fff" or "\uac00" <= ch <= "\ud7af"
               for ch in (text or ""))


class AnchorDB:
    """SQLite storage with graph layer for memory synapses."""

    MAX_EDGE_WEIGHT = 10.0  # Synaptic saturation

    # Single-character tokens the keyword lane may keep (see _tokenize_query).
    # Class-level default so it exists on every instance; assign a set on the
    # instance to customize: ``mem.db.keyword_single_char_allow = {"凤"}``.
    keyword_single_char_allow: set = frozenset()

    def __init__(self, db_path: str):
        self.db_path = db_path
        self._ctx_ok = False
        # v1.26: FTS5 pre-filter for the keyword lane (ANCHOR_KEYWORD_FTS=0 turns it off; LIKE scan stays the fallback).
        self.use_fts = os.getenv("ANCHOR_KEYWORD_FTS", "1").strip() not in ("0", "off", "false")
        self._init_tables()

    def _conn(self):
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        # v1.25: the proxy and the MCP server are documented to share one store from two
        # processes. WAL lets a reader proceed while the other writes; busy_timeout waits
        # instead of raising "database is locked" on the first contention.
        try:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA busy_timeout = 5000")
        except sqlite3.DatabaseError:
            pass
        return conn

    def _init_tables(self):
        with self._conn() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS memories (
                    memory_id   TEXT PRIMARY KEY,
                    text        TEXT NOT NULL,
                    timestamp   TEXT NOT NULL,
                    usage_count INTEGER DEFAULT 0,
                    last_used   TEXT,
                    tag         TEXT DEFAULT 'general',
                    tier        TEXT DEFAULT 'short',
                    pinned      INTEGER DEFAULT 0,
                    emotion_score REAL DEFAULT 0.5
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS edges (
                    source_id   TEXT NOT NULL,
                    target_id   TEXT NOT NULL,
                    weight      REAL DEFAULT 1.0,
                    created     TEXT NOT NULL,
                    last_fired  TEXT NOT NULL,
                    PRIMARY KEY (source_id, target_id),
                    FOREIGN KEY (source_id) REFERENCES memories(memory_id) ON DELETE CASCADE,
                    FOREIGN KEY (target_id) REFERENCES memories(memory_id) ON DELETE CASCADE
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_edges_source ON edges(source_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_edges_target ON edges(target_id)")
            # Comments table — memory as conversation space (design: Veille & 吱吱)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS comments (
                    comment_id  TEXT PRIMARY KEY,
                    memory_id   TEXT NOT NULL REFERENCES memories(memory_id) ON DELETE CASCADE,
                    content     TEXT NOT NULL,
                    author      TEXT DEFAULT 'ai',
                    reply_to    TEXT REFERENCES comments(comment_id),
                    read_by_ai  INTEGER DEFAULT 0,
                    read_by_human INTEGER DEFAULT 0,
                    created_at  TEXT NOT NULL
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_comments_memory ON comments(memory_id)")
            # Annotations — append-only notes on memories (design: Altair)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS annotations (
                    annotation_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    memory_id   TEXT NOT NULL REFERENCES memories(memory_id) ON DELETE CASCADE,
                    text        TEXT NOT NULL,
                    created_at  TEXT NOT NULL
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_annotations_memory ON annotations(memory_id)")
            # Event log — immutable record of all operations (inspired by event sourcing)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS events (
                    event_id    INTEGER PRIMARY KEY AUTOINCREMENT,
                    memory_id   TEXT,
                    event_type  TEXT NOT NULL,
                    detail      TEXT DEFAULT '',
                    created_at  TEXT NOT NULL
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_events_memory ON events(memory_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_events_type ON events(event_type)")
            # v1.25: wakeup / calendar reads / list_all walked the whole table.
            conn.execute("CREATE INDEX IF NOT EXISTS idx_memories_timestamp ON memories(timestamp)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_memories_tier_ts ON memories(tier, timestamp)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_memories_pinned ON memories(pinned)")
            conn.commit()
        self._ensure_context_column()
        self._ensure_visual_column()
        self._ensure_fts()

    # ── v1.26: FTS5 pre-filter for the keyword lane ──
    # The LIKE lane scans the whole table per token (v1.25 made it rank before LIMIT, which made
    # the scan unavoidable). memories_fts holds the same text pre-segmented by the same tokenizer
    # the query side uses (jieba when installed), so a keyword query first asks FTS for candidate
    # ids (prefix match per token) and the LIKE+ORDER query then runs only over those rows. Zero
    # FTS candidates → the full LIKE scan runs exactly as before. Mid-word English substrings
    # ("hose" inside "firehose") are the one thing FTS cannot see. v1.34: CJK queries skip the
    # pre-filter — jieba does NOT segment the same word the same way in every sentence. ANCHOR_KEYWORD_FTS=0 disables the pre-filter entirely.
    def _ensure_fts(self):
        if not self.use_fts:
            return
        try:
            with self._conn() as conn:
                conn.execute("CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(memory_id UNINDEXED, toks, tokenize='unicode61')")
                n_fts = conn.execute("SELECT count(*) FROM memories_fts").fetchone()[0]
                n_mem = conn.execute("SELECT count(*) FROM memories").fetchone()[0]
                if n_fts == 0 and n_mem > 0:
                    rows = conn.execute("SELECT memory_id, text FROM memories").fetchall()
                    conn.executemany("INSERT INTO memories_fts(memory_id, toks) VALUES (?, ?)",
                                     [(r["memory_id"], self._fts_tokens(r["text"])) for r in rows])
                conn.commit()
        except sqlite3.DatabaseError as e:
            print(f"[AnchorDB] FTS5 unavailable, keyword lane stays on LIKE: {e}", file=sys.stderr)
            self.use_fts = False

    def _fts_tokens(self, text: str) -> str:
        """Text → space-joined lower-case tokens, same segmenter as the query side (jieba if installed)."""
        import re as _re
        text = text or ""
        try:
            import jieba
            raw = jieba.cut(text)
        except ImportError:
            raw = _re.split(r"[\s,;:!?/\-+()，。；：！？、（）\"'“”‘’]+", text)
        toks = []
        for t in raw:
            t = t.strip().lower()
            if t and _re.search(r"\w|[一-鿿]", t):
                toks.append(t)
        return " ".join(toks)

    def _fts_upsert(self, conn, memory_id: str, text: str) -> None:
        if not self.use_fts:
            return
        try:
            conn.execute("DELETE FROM memories_fts WHERE memory_id = ?", (memory_id,))
            conn.execute("INSERT INTO memories_fts(memory_id, toks) VALUES (?, ?)", (memory_id, self._fts_tokens(text)))
        except sqlite3.DatabaseError as e:
            print(f"[AnchorDB] FTS upsert failed (non-fatal): {e}", file=sys.stderr)

    def _fts_delete(self, conn, ids: list) -> None:
        if not self.use_fts or not ids:
            return
        try:
            for i in range(0, len(ids), 400):
                chunk = list(ids[i:i + 400])
                conn.execute(f"DELETE FROM memories_fts WHERE memory_id IN ({','.join('?' * len(chunk))})", chunk)
        except sqlite3.DatabaseError as e:
            print(f"[AnchorDB] FTS delete failed (non-fatal): {e}", file=sys.stderr)

    def _fts_candidates(self, conn, keywords: list, cap: int) -> list:
        """Memory ids whose token column prefix-matches any keyword; [] when FTS is off or nothing matches.

        v1.34: skipped (→ full LIKE scan) when any keyword contains CJK. jieba segments a word
        differently depending on what surrounds it — 头像 in the query, 鹅头/像 or 圆头/像 in the
        stored text — so a prefix match on tokens misses rows that LIKE finds. Measured on a real
        5.4k store: 头像 lost 126 of 199 rows, 颠锅 39 of 225. Latin-script queries keep the
        pre-filter (whitespace tokenisation is stable on both sides)."""
        if not self.use_fts or not keywords:
            return []
        if any(_HAS_CJK(kw) for kw in keywords):
            return []
        terms = []
        for kw in keywords:
            kw = (kw or "").strip().lower().replace('"', "")
            if kw:
                terms.append(f'"{kw}"*')
        if not terms:
            return []
        try:
            rows = conn.execute(
                "SELECT memory_id FROM memories_fts WHERE memories_fts MATCH ? ORDER BY bm25(memories_fts) LIMIT ?",
                (" OR ".join(terms), cap)).fetchall()
            return [r["memory_id"] for r in rows]
        except sqlite3.DatabaseError as e:
            print(f"[AnchorDB] FTS query failed, falling back to LIKE: {e}", file=sys.stderr)
            return []

    def _ensure_context_column(self):
        """Add context column if missing. text = search summary, context = full original.
        v1.26: checked once per AnchorDB instance (it used to probe the schema on every insert/get_context)."""
        if getattr(self, "_ctx_ok", False):
            return
        with self._conn() as conn:
            try:
                conn.execute("SELECT context FROM memories LIMIT 1")
            except sqlite3.OperationalError:
                conn.execute("ALTER TABLE memories ADD COLUMN context TEXT DEFAULT ''")
                conn.commit()
        self._ctx_ok = True

    def _ensure_visual_column(self):
        """Add visual_embedding column if missing. For Anchor Vision integration."""
        with self._conn() as conn:
            try:
                conn.execute("SELECT visual_embedding FROM memories LIMIT 1")
            except sqlite3.OperationalError:
                conn.execute("ALTER TABLE memories ADD COLUMN visual_embedding TEXT DEFAULT ''")
                conn.commit()

    # ── Event Log (immutable) ──

    def log_event(self, memory_id: str, event_type: str, detail: str = ""):
        """Log an immutable event. Types: created, updated, searched, connected, annotated, deleted, visual_stored."""
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO events (memory_id, event_type, detail, created_at) VALUES (?, ?, ?, ?)",
                (memory_id, event_type, detail, datetime.utcnow().isoformat()),
            )
            conn.commit()

    def get_events(self, memory_id: str, limit: int = 50) -> list:
        """Get event history for a memory."""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT event_id, event_type, detail, created_at FROM events "
                "WHERE memory_id = ? ORDER BY created_at DESC LIMIT ?",
                (memory_id, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_recent_events(self, limit: int = 20, event_type: str = None) -> list:
        """Get recent events across all memories."""
        with self._conn() as conn:
            if event_type:
                rows = conn.execute(
                    "SELECT event_id, memory_id, event_type, detail, created_at FROM events "
                    "WHERE event_type = ? ORDER BY created_at DESC LIMIT ?",
                    (event_type, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT event_id, memory_id, event_type, detail, created_at FROM events "
                    "ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [dict(r) for r in rows]

    # ── Annotations (append-only) ──

    def annotate(self, memory_id: str, text: str) -> int:
        """Add an annotation to a memory. Append-only — never delete or edit."""
        with self._conn() as conn:
            cur = conn.execute(
                "INSERT INTO annotations (memory_id, text, created_at) VALUES (?, ?, ?)",
                (memory_id, text, datetime.utcnow().isoformat()),
            )
            conn.commit()
        self.log_event(memory_id, "annotated", text[:100])
        return cur.lastrowid

    def get_annotations(self, memory_id: str) -> list:
        """Get all annotations for a memory, oldest first."""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT annotation_id, text, created_at FROM annotations "
                "WHERE memory_id = ? ORDER BY created_at ASC",
                (memory_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def search_annotations(self, query: str, limit: int = 5) -> list:
        """Search annotations text. Returns matching memory_ids."""
        words = query.strip().split()
        if not words:
            return []
        where = " AND ".join(["a.text LIKE ?"] * len(words))
        params = [f"%{w}%" for w in words]
        with self._conn() as conn:
            rows = conn.execute(
                f"SELECT DISTINCT a.memory_id, a.text, a.created_at FROM annotations a "
                f"WHERE {where} ORDER BY a.created_at DESC LIMIT ?",
                params + [limit],
            ).fetchall()
        return [dict(r) for r in rows]

    # ── Visual Embedding (Anchor Vision integration) ──

    def set_visual_embedding(self, memory_id: str, embedding_json: str):
        """Store a visual embedding (CLIP vector as JSON string) for a memory."""
        self._ensure_visual_column()
        with self._conn() as conn:
            conn.execute(
                "UPDATE memories SET visual_embedding = ? WHERE memory_id = ?",
                (embedding_json, memory_id),
            )
            conn.commit()

    def get_visual_embedding(self, memory_id: str) -> str:
        """Get visual embedding for a memory. Returns JSON string or empty."""
        self._ensure_visual_column()
        with self._conn() as conn:
            row = conn.execute(
                "SELECT visual_embedding FROM memories WHERE memory_id = ?",
                (memory_id,),
            ).fetchone()
        return row["visual_embedding"] if row and row["visual_embedding"] else ""

    def find_visual_memories(self) -> list:
        """Get all memories that have visual embeddings."""
        self._ensure_visual_column()
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT memory_id, text, visual_embedding FROM memories "
                "WHERE visual_embedding != '' AND visual_embedding IS NOT NULL"
            ).fetchall()
        return [dict(r) for r in rows]

    # ── Memory CRUD ──

    def insert(self, memory_id: str, text: str, tag: str = "general",
               tier: str = "short", emotion_score: float = 0.5,
               context: str = "", timestamp: str = None):
        """Insert a memory; re-inserting an existing id UPDATES it in place.

        First write = INSERT. Re-store of an existing id = UPSERT that updates
        content fields WITHOUT deleting the row.

        ⚠️ Was `INSERT OR REPLACE`, which on a key conflict DELETEs the old row
        then INSERTs — and the DELETE fires the edges table's ON DELETE CASCADE,
        wiping EVERY edge (Hebbian history + manual links) of any memory that
        gets re-stored. Verified: connect(A,B,2.0) → insert(A,...) → edge A↔B
        becomes None. Native UPSERT (ON CONFLICT DO UPDATE) updates fields with
        no DELETE, so edges survive. Two fields with independent lifecycles are
        PRESERVED via COALESCE (only the first write sets them):
          - timestamp:     a revision must not make an old memory look new
                           (would break recency ordering);
          - emotion_score: emotion propagation / dream-pass own it; a text edit
                           must not reset it.
        """
        self._ensure_context_column()
        # v1.18: `timestamp` lets a caller carry an ORIGINAL event time onto a new row
        # (split pieces inherit their parent's time; imports keep their source time).
        # Only honoured on the first write — the UPSERT below never moves an existing one.
        now = timestamp or datetime.utcnow().isoformat()
        if timestamp:
            # v1.25: the store's time base is naive UTC. A caller-supplied "2026-11-14T18:00+08:00"
            # or "...Z" is converted here once, instead of raising later inside the recency boost.
            from anchor_guards import parse_ts_naive
            _dt = parse_ts_naive(timestamp)
            if _dt is not None:
                now = _dt.isoformat()
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO memories (memory_id, text, timestamp, tag, tier, emotion_score, context)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(memory_id) DO UPDATE SET
                    text          = excluded.text,
                    tag           = excluded.tag,
                    tier          = excluded.tier,
                    context       = excluded.context,
                    timestamp     = COALESCE(memories.timestamp, excluded.timestamp),
                    emotion_score = COALESCE(memories.emotion_score, excluded.emotion_score)
                """,
                (memory_id, text, now, tag, tier, emotion_score, context),
            )
            self._fts_upsert(conn, memory_id, text)
            conn.commit()
        self.log_event(memory_id, "created", f"tag={tag} tier={tier}")

    def get(self, memory_id: str) -> dict:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM memories WHERE memory_id = ?", (memory_id,)
            ).fetchone()
        return dict(row) if row else None

    # ── v1.18: nothing leaves the store without a verbatim copy ──
    # Every row about to be deleted (explicit delete, merge, split, short-tier
    # decay) is first appended to `deleted_memories.jsonl` next to the database.
    # If the archive write fails, the delete does not happen. Forgetting still
    # works exactly as before; it is just recoverable now.
    def archive_path(self) -> str:
        return os.path.join(os.path.dirname(os.path.abspath(self.db_path)), "deleted_memories.jsonl")

    def archive_rows(self, memory_ids: list, reason: str = "deleted") -> list:
        """Append the full rows for `memory_ids` to the delete archive.
        Returns the ids that are SAFE to delete: archived, or not present at all."""
        import json
        safe, lines = [], []
        with self._conn() as conn:
            for mid in memory_ids:
                row = conn.execute("SELECT * FROM memories WHERE memory_id = ?", (mid,)).fetchone()
                if row is None:
                    safe.append(mid)
                    continue
                lines.append((mid, json.dumps(
                    {"deleted_at": datetime.utcnow().isoformat(), "reason": reason, "row": dict(row)},
                    ensure_ascii=False, default=str)))
        if lines:
            try:
                with open(self.archive_path(), "a", encoding="utf-8") as f:
                    for _mid, line in lines:
                        f.write(line + "\n")
                safe.extend(mid for mid, _ in lines)
            except Exception as e:
                print(f"[AnchorDB] delete archive write failed ({e}) — {len(lines)} rows NOT deleted", file=sys.stderr)
        return safe

    def delete(self, memory_id: str, reason: str = "deleted", archived: bool = False) -> bool:
        """archived=True: the caller already archived this row (AnchorMemory.delete does,
        so the copy exists before the vector is touched)."""
        if not archived and memory_id not in self.archive_rows([memory_id], reason):
            return False
        self.log_event(memory_id, "deleted", reason)
        with self._conn() as conn:
            # Application-level cascade: some SQLite builds (notably Windows
            # default) silently fail to enforce PRAGMA foreign_keys = ON, leaving
            # ON DELETE CASCADE inert and raising FK constraint violations later
            # when consolidate/dream-pass runs. Belt-and-suspenders: delete edges
            # explicitly before the memory itself. No-op on platforms where the
            # cascade fired.
            conn.execute(
                "DELETE FROM edges WHERE source_id = ? OR target_id = ?",
                (memory_id, memory_id),
            )
            conn.execute("DELETE FROM memories WHERE memory_id = ?", (memory_id,))
            self._fts_delete(conn, [memory_id])
            conn.commit()
        return True

    def list_all(self, limit: int = 50, offset: int = 0) -> list:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT memory_id, text, timestamp, tag, tier FROM memories "
                "ORDER BY timestamp DESC LIMIT ? OFFSET ?",
                (limit, offset)
            ).fetchall()
        return [dict(r) for r in rows]

    def _tokenize_query(self, query: str) -> list:
        """Tokenize a search query for multi-keyword matching.

        Uses jieba (Chinese segmentation) if installed — handles Chinese without
        spaces by recognizing word boundaries via prefix dictionary. Mixed
        Chinese/English text is also handled correctly.

        Falls back to whitespace+punctuation split if jieba is not installed.

        v1.14: every token needs >= 2 chars — single CJK characters included.
        A lone character LIKE-matches as a substring of every compound that
        contains it ("草" hits 草莓/草稿/草原...), so in production a query
        like "你给了他草" returned ten keyword hits and none were about grass.
        The only exemption is ``keyword_single_char_allow`` — a set you can
        populate with single-character proper names (e.g. {"凤", "聿"}) that
        genuinely mean one thing in your data.
        """
        import re

        try:
            import jieba
            raw_tokens = list(jieba.cut(query))
        except ImportError:
            raw_tokens = re.split(r'[\s,;:!?/\-+()]+', query)

        keywords = []
        for t in raw_tokens:
            t = t.strip()
            if not t:
                continue
            if not re.search(r'\w|[一-鿿]', t):
                continue
            # v1.21: function words never qualify. "what did I say about X" used to
            # produce ["what", "did", "say", "about", "X"] and LIKE-match the whole
            # store on "what"/"did" — the keyword lane then returned the first N rows
            # in insertion order with a flat score. Override/extend via
            # ``keyword_stopwords`` on the instance.
            if t.lower() in getattr(self, "keyword_stopwords", DEFAULT_KEYWORD_STOPWORDS):
                continue
            if len(t) >= 2 or t in self.keyword_single_char_allow:
                keywords.append(t)
        return keywords

    # v1.27 (ported from the house gateway, 2026-09-19 "小鸡案"): jieba keeps 「姥姥家」 as one word, so the
    # keyword lane never saw memories that only say 「姥姥」. A handful of deterministic locative /
    # plural suffixes are stripped and the root joins the SAME concept group as the surface word:
    # a row matching either variant counts once, the denominator is the number of groups, so the
    # expansion cannot dilute the match score. Zero model, zero wordlist; the cost of a wrong root
    # is one extra LIKE candidate.
    _ROOT_SUFFIXES = ("家里", "那边", "那儿", "这边", "家", "们", "里", "那", "边")

    @classmethod
    def _root_variants(cls, kw: str) -> list:
        kw = (kw or "").strip()
        if len(kw) < 3 or not all("一" <= c <= "鿿" for c in kw):
            return []
        for suf in cls._ROOT_SUFFIXES:   # longer suffixes first
            if kw.endswith(suf):
                root = kw[: -len(suf)]
                return [root] if len(root) >= 2 else []
        return []

    def keyword_groups(self, query: str) -> list:
        """Query → concept groups: [[surface, root?], ...]. Same tokenizer and stopwords as before."""
        return [[kw, *self._root_variants(kw)] for kw in self._tokenize_query(query)]

    def memories_by_date_range(self, start_iso: str, end_iso: str, limit: int = 1000) -> list:
        """Rows with start_iso <= timestamp < end_iso, oldest first (v1.14).

        Timestamps are ISO strings written by insert() (UTC), so a plain
        string comparison is chronological. Used by read_memories_by_date —
        the calendar path: when you know *when*, you don't have to gamble on
        semantic similarity finding it.
        """
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT memory_id, text, timestamp, tag, tier, pinned, emotion_score "
                "FROM memories WHERE timestamp >= ? AND timestamp < ? "
                "ORDER BY timestamp ASC LIMIT ?",
                (start_iso, end_iso, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def keyword_df(self, groups: list, tag: str = None) -> tuple:
        """v1.34: (row count, [rows matching each concept group]) in one scan. A row counts for a
        group when it contains any variant of it (surface or root), the same rule the keyword lane
        scores with. Used to weight words by rarity and to drop words most memories contain."""
        groups = [list(g or []) for g in (groups or [])]
        if not groups:
            return 0, []
        with self._conn() as conn:
            # Cache keyed on the store's shape: the counts are a full-table aggregate (FTS cannot
            # answer them), so a repeated word — the proxy asks several intents per turn, and the
            # same names recur all day — is counted once per store change, not once per query.
            if tag:
                stamp = tuple(conn.execute("SELECT COUNT(*), MAX(rowid) FROM memories WHERE tag = ?", (tag,)).fetchone())
            else:
                stamp = tuple(conn.execute("SELECT COUNT(*), MAX(rowid) FROM memories").fetchone())
            cache = getattr(self, "_df_cache", None)
            if cache is None or cache.get("_stamp") != (stamp, tag) or len(cache) > 2048:
                cache = self._df_cache = {"_stamp": (stamp, tag)}
            keys = [tuple(_clean_groups([g])[0]) if _clean_groups([g]) else () for g in groups]
            todo = [k for k in dict.fromkeys(keys) if k and k not in cache]
            if todo:
                cases, params = [], []
                for k in todo:
                    cases.append("SUM(CASE WHEN (" + " OR ".join([_LIKE] * len(k)) + ") THEN 1 ELSE 0 END)")
                    params.extend(_like_pat(v) for v in k)
                sql = f"SELECT {', '.join(cases)} FROM memories"
                if tag:
                    sql += " WHERE tag = ?"
                    params.append(tag)
                row = conn.execute(sql, params).fetchone()
                for k, x in zip(todo, tuple(row)):
                    cache[k] = int(x or 0)
        return int(stamp[0] or 0), [cache.get(k, 0) if k else 0 for k in keys]

    def keyword_search(self, query: str, limit: int = 5, tag: str = None,
                       groups: list = None, weights: list = None) -> list:
        """Search memories + annotations by keyword.

        Tokenizes query (Chinese-aware via jieba if installed), then runs
        multi-keyword OR LIKE matching. A search like "记忆质量问题" gets
        segmented to ["记忆", "质量", "问题"] and any memory containing any
        of those tokens matches.
        """
        # v1.34: callers that already hold concept groups (the keyword lane) pass them, with optional
        # per-group weights, so the pool is ranked by the same rarity the lane scores with.
        if groups is not None:
            groups = _clean_groups(groups)
            if weights is not None and len(weights) != len(groups):
                weights = None
        else:
            groups = self.keyword_groups(query)
            weights = None
            if not groups:
                # Fallback: treat whole query as a single token
                groups = [[query.strip()]] if query.strip() else []
        if not groups:
            return []
        keywords = [v for g in groups for v in g]   # every surface word + root variant (v1.27)

        like_clauses = " OR ".join([_LIKE] * len(keywords))
        like_params = [_like_pat(kw) for kw in keywords]
        # v1.25: rank by matched-keyword count BEFORE the LIMIT. Without this the pool was the
        # first `limit` rows in rowid order, and a store with >limit rows containing one common
        # token silently dropped the rows that matched every token (outside review, 2026-11-14).
        # No timestamp tie-break: the lane must not pre-decide recency (v1.10 lesson).
        # v1.27: one CASE per concept group (surface OR root), so a root hit ranks like a surface hit.
        from anchor_guards import kw_order_by
        group_clauses = ["(" + " OR ".join([_LIKE] * len(g)) + ")" for g in groups]
        order_by = kw_order_by(group_clauses, weights)
        order_params = [_like_pat(v) for g in groups for v in g]

        with self._conn() as conn:
            # v1.26: FTS5 pre-filter — ask the token index for candidates first, then run the exact
            # LIKE+ORDER query only over those rows. No candidates → full scan, exactly as before.
            cand = self._fts_candidates(conn, keywords, cap=max(limit * 4, 1200))
            scope_sql, scope_params = "", []
            if cand:
                scope_sql = f" AND memory_id IN ({','.join('?' * len(cand))})"
                scope_params = list(cand)
            if tag:
                rows = conn.execute(
                    f"SELECT memory_id, text, timestamp, tag FROM memories "
                    f"WHERE ({like_clauses}) AND tag = ?{scope_sql}{order_by} LIMIT ?",
                    like_params + [tag] + scope_params + order_params + [limit]
                ).fetchall()
            else:
                rows = conn.execute(
                    f"SELECT memory_id, text, timestamp, tag FROM memories "
                    f"WHERE ({like_clauses}){scope_sql}{order_by} LIMIT ?",
                    like_params + scope_params + order_params + [limit]
                ).fetchall()
            results = [dict(r) for r in rows]
            found_ids = {r["memory_id"] for r in results}

            # Also search in annotations
            ann_like = " OR ".join(["a.text LIKE ? ESCAPE '\\'"] * len(keywords))
            ann_rows = conn.execute(
                f"SELECT DISTINCT a.memory_id FROM annotations a "
                f"WHERE ({ann_like}) LIMIT ?",
                like_params + [limit]
            ).fetchall()
            for ar in ann_rows:
                mid = ar["memory_id"]
                if mid not in found_ids:
                    mem = conn.execute(
                        "SELECT memory_id, text, timestamp, tag FROM memories "
                        "WHERE memory_id = ?", (mid,)
                    ).fetchone()
                    if mem:
                        results.append(dict(mem))
                        found_ids.add(mid)

        return results[:limit]

    # ── Tier management ──

    def set_tier(self, memory_id: str, tier: str):
        with self._conn() as conn:
            conn.execute("UPDATE memories SET tier = ? WHERE memory_id = ?", (tier, memory_id))
            conn.commit()

    def short_expired_ids(self, days: int = 14) -> list:
        """Ids of short-tier memories older than N days (read-only)."""
        cutoff = (datetime.utcnow() - timedelta(days=days)).isoformat()
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT memory_id FROM memories WHERE tier = 'short' AND timestamp < ?",
                (cutoff,)
            ).fetchall()
        return [r[0] for r in rows]

    def decay_short(self, days: int = 14, ids: list = None, archived: bool = False) -> int:
        """Delete short-tier memories older than N days (SQLite side).

        v1.18: each row is archived to deleted_memories.jsonl first and gets a
        'decayed' event; rows whose archive write failed are left for the next
        pass. Prefer AnchorMemory.decay_short(), which also removes the vectors —
        calling this directly leaves them behind in the vector store."""
        ids = self.short_expired_ids(days) if ids is None else list(ids)
        if not archived:
            ids = self.archive_rows(ids, reason=f"decay_short>{days}d")
        if not ids:
            return 0
        n = 0
        with self._conn() as conn:
            for i in range(0, len(ids), 400):
                chunk = ids[i:i + 400]
                q = ",".join("?" * len(chunk))
                conn.execute(f"DELETE FROM edges WHERE source_id IN ({q}) OR target_id IN ({q})", chunk + chunk)
                n += conn.execute(f"DELETE FROM memories WHERE memory_id IN ({q})", chunk).rowcount
                self._fts_delete(conn, chunk)
            conn.commit()
        for mid in ids:
            try:
                self.log_event(mid, "decayed", f"short-tier >{days}d")
            except Exception:
                pass
        return n

    # ── Citation tracking ──

    def stats_for(self, memory_ids: list) -> dict:
        """v1.26: {memory_id: (usage_count, emotion_score)} in one query (search used to open two
        connections per candidate)."""
        ids = [m for m in dict.fromkeys(memory_ids) if m]
        out = {}
        if not ids:
            return out
        with self._conn() as conn:
            for i in range(0, len(ids), 400):
                chunk = ids[i:i + 400]
                for r in conn.execute(
                        f"SELECT memory_id, usage_count, emotion_score FROM memories WHERE memory_id IN ({','.join('?' * len(chunk))})",
                        chunk).fetchall():
                    out[r["memory_id"]] = (int(r["usage_count"] or 0),
                                           float(r["emotion_score"]) if r["emotion_score"] is not None else 0.5)
        return out

    def cite_batch(self, memory_ids: list) -> None:
        """v1.26: usage_count+1 for all given ids in one statement."""
        ids = [m for m in dict.fromkeys(memory_ids) if m]
        if not ids:
            return
        now = datetime.utcnow().isoformat()
        with self._conn() as conn:
            for i in range(0, len(ids), 400):
                chunk = ids[i:i + 400]
                conn.execute(
                    f"UPDATE memories SET usage_count = usage_count + 1, last_used = ? WHERE memory_id IN ({','.join('?' * len(chunk))})",
                    [now] + chunk)
            conn.commit()

    def contexts_for(self, memory_ids: list) -> dict:
        """v1.26: {memory_id: context} for the ids that have one, in one query."""
        ids = [m for m in dict.fromkeys(memory_ids) if m]
        out = {}
        if not ids:
            return out
        self._ensure_context_column()
        with self._conn() as conn:
            for i in range(0, len(ids), 400):
                chunk = ids[i:i + 400]
                for r in conn.execute(
                        f"SELECT memory_id, context FROM memories WHERE memory_id IN ({','.join('?' * len(chunk))})",
                        chunk).fetchall():
                    if r["context"]:
                        out[r["memory_id"]] = r["context"]
        return out

    def row_count(self) -> int:
        """v1.35: number of memories in SQLite."""
        with self._conn() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] or 0)

    def get_citation_count(self, memory_id: str) -> int:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT usage_count FROM memories WHERE memory_id = ?", (memory_id,)
            ).fetchone()
        return row["usage_count"] if row else 0

    def cite(self, memory_id: str):
        with self._conn() as conn:
            conn.execute(
                "UPDATE memories SET usage_count = usage_count + 1, last_used = ? WHERE memory_id = ?",
                (datetime.utcnow().isoformat(), memory_id),
            )
            conn.commit()

    # ── Emotion scoring ──

    def get_context(self, memory_id: str) -> str:
        """Get the full context field for a memory."""
        self._ensure_context_column()
        with self._conn() as conn:
            row = conn.execute(
                "SELECT context FROM memories WHERE memory_id = ?", (memory_id,)
            ).fetchone()
        return row["context"] if row and row["context"] else ""

    def get_emotion_score(self, memory_id: str) -> float:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT emotion_score FROM memories WHERE memory_id = ?", (memory_id,)
            ).fetchone()
        if row and row["emotion_score"] is not None:
            return row["emotion_score"]
        return 0.5

    def set_emotion_score(self, memory_id: str, score: float):
        with self._conn() as conn:
            conn.execute(
                "UPDATE memories SET emotion_score = ? WHERE memory_id = ?",
                (max(0.0, min(1.0, score)), memory_id)
            )
            conn.commit()

    def equalize_emotion_scores(self, nudge: float = 0.05, threshold: float = 0.2) -> int:
        """Bidirectional emotion score equilibration across connected memories."""
        updated = 0
        with self._conn() as conn:
            memories = conn.execute(
                "SELECT memory_id, emotion_score FROM memories WHERE emotion_score IS NOT NULL"
            ).fetchall()

            for m in memories:
                mid = m["memory_id"]
                my_score = m["emotion_score"] or 0.5

                neighbors = conn.execute("""
                    SELECT m.emotion_score FROM memories m
                    INNER JOIN edges e ON (e.target_id = m.memory_id AND e.source_id = ?)
                       OR (e.source_id = m.memory_id AND e.target_id = ?)
                    WHERE m.emotion_score IS NOT NULL AND e.weight >= 0.5
                """, (mid, mid)).fetchall()

                if not neighbors:
                    continue

                avg_neighbor = sum(n["emotion_score"] or 0.5 for n in neighbors) / len(neighbors)
                diff = avg_neighbor - my_score

                if abs(diff) > threshold:
                    new_score = my_score + nudge * (1 if diff > 0 else -1)
                    new_score = max(0.0, min(1.0, new_score))
                    conn.execute(
                        "UPDATE memories SET emotion_score = ? WHERE memory_id = ?",
                        (new_score, mid)
                    )
                    updated += 1

            conn.commit()
        return updated

    # ── Graph layer: synaptic edges ──

    def _upsert_edge(self, conn, source_id: str, target_id: str,
                     weight: float, now: str):
        # Self-loop guard: a memory must never have an edge to itself. Without
        # this, connect(A,A) writes an A→A edge and get_neighbors(A) returns A
        # as its own neighbor (associative recall would re-feed a memory to
        # itself). Dedup-merge edge migration is another source (a survivor↔dup
        # edge becomes survivor→survivor). All edge writes funnel through here,
        # so one guard covers every path. source == target → no-op.
        if source_id == target_id:
            return
        conn.execute("""
            INSERT INTO edges (source_id, target_id, weight, created, last_fired)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(source_id, target_id) DO UPDATE SET
                weight = MIN(edges.weight + excluded.weight, ?),
                last_fired = excluded.last_fired
        """, (source_id, target_id, weight, now, now, self.MAX_EDGE_WEIGHT))

    def connect(self, source_id: str, target_id: str, weight: float = 1.0):
        self.log_event(source_id, "connected", f"to={target_id} weight={weight}")
        """Create or strengthen a bidirectional edge between memories."""
        now = datetime.utcnow().isoformat()
        with self._conn() as conn:
            self._upsert_edge(conn, source_id, target_id, weight, now)
            self._upsert_edge(conn, target_id, source_id, weight, now)
            conn.commit()

    def connect_batch(self, pairs: list, weight: float = 0.2):
        """Batch connect pairs of memories (for Hebbian learning)."""
        now = datetime.utcnow().isoformat()
        with self._conn() as conn:
            for source_id, target_id in pairs:
                self._upsert_edge(conn, source_id, target_id, weight, now)
                self._upsert_edge(conn, target_id, source_id, weight, now)
            conn.commit()

    def get_neighbors(self, memory_id: str, min_weight: float = 0.5,
                      limit: int = 5) -> list:
        with self._conn() as conn:
            rows = conn.execute("""
                SELECT target_id as memory_id, weight FROM edges
                WHERE source_id = ? AND weight >= ?
                ORDER BY weight DESC LIMIT ?
            """, (memory_id, min_weight, limit)).fetchall()
        return [dict(r) for r in rows]

    def neighbors_many(self, memory_ids: list, min_weight: float = 0.5, limit: int = 5) -> dict:
        """v1.35: get_neighbors for several ids over one connection: {memory_id: [{memory_id, weight}, …]}."""
        out = {}
        with self._conn() as conn:
            for mid in dict.fromkeys(memory_ids or []):
                out[mid] = [dict(r) for r in conn.execute(
                    "SELECT target_id as memory_id, weight FROM edges WHERE source_id = ? AND weight >= ? "
                    "ORDER BY weight DESC LIMIT ?", (mid, min_weight, limit)).fetchall()]
        return out

    def get_many(self, memory_ids: list) -> dict:
        """v1.35: {memory_id: row dict} in one query (missing ids are absent)."""
        ids = [m for m in dict.fromkeys(memory_ids or []) if m]
        out = {}
        if not ids:
            return out
        with self._conn() as conn:
            for i in range(0, len(ids), 400):
                chunk = ids[i:i + 400]
                for r in conn.execute(f"SELECT * FROM memories WHERE memory_id IN ({','.join('?' * len(chunk))})", chunk):
                    out[r["memory_id"]] = dict(r)
        return out

    def get_edge_weight(self, source_id: str, target_id: str):
        with self._conn() as conn:
            row = conn.execute(
                "SELECT weight FROM edges WHERE source_id = ? AND target_id = ?",
                (source_id, target_id)
            ).fetchone()
        return row["weight"] if row else None

    def migrate_edges(self, from_id: str, to_id: str) -> int:
        """Move all of `from_id`'s edges onto `to_id` (the survivor of a merge).
        Each (from_id → X) becomes (to_id → X) and (X → from_id) becomes
        (X → to_id) via _upsert_edge, which handles the tricky cases for free:
        colliding edges saturate-add (MIN(sum, MAX_EDGE_WEIGHT)); a self-loop
        (an existing to_id↔from_id edge becoming to_id→to_id) is dropped by the
        _upsert_edge self-loop guard. The old from_id rows are then removed.
        Returns the number of source edge rows migrated."""
        now = datetime.utcnow().isoformat()
        with self._conn() as conn:
            outgoing = conn.execute(
                "SELECT target_id, weight FROM edges WHERE source_id = ?", (from_id,)
            ).fetchall()
            incoming = conn.execute(
                "SELECT source_id, weight FROM edges WHERE target_id = ?", (from_id,)
            ).fetchall()
            migrated = 0
            for r in outgoing:
                self._upsert_edge(conn, to_id, r["target_id"], r["weight"], now)
                migrated += 1
            for r in incoming:
                self._upsert_edge(conn, r["source_id"], to_id, r["weight"], now)
                migrated += 1
            conn.execute("DELETE FROM edges WHERE source_id = ? OR target_id = ?",
                         (from_id, from_id))
            conn.commit()
        return migrated

    def decay_edges(self, min_weight: float = 0.1, decay_factor: float = 0.9) -> int:
        """Weaken all edges by decay_factor. Delete edges below min_weight."""
        with self._conn() as conn:
            conn.execute("UPDATE edges SET weight = weight * ?", (decay_factor,))
            cursor = conn.execute("DELETE FROM edges WHERE weight < ?", (min_weight,))
            conn.commit()
        return cursor.rowcount

    def decay_strong_edges(self, min_weight: float = 1.5, decay_factor: float = 0.95) -> int:
        """Slowly decay strong manual edges so they don't permanently dominate."""
        with self._conn() as conn:
            cursor = conn.execute(
                "UPDATE edges SET weight = weight * ? WHERE weight >= ?",
                (decay_factor, min_weight)
            )
            conn.commit()
        return cursor.rowcount

    # ── Pinning ──

    def pin(self, memory_id: str):
        with self._conn() as conn:
            conn.execute("UPDATE memories SET pinned = 1 WHERE memory_id = ?", (memory_id,))
            conn.commit()

    def unpin(self, memory_id: str):
        with self._conn() as conn:
            conn.execute("UPDATE memories SET pinned = 0 WHERE memory_id = ?", (memory_id,))
            conn.commit()

    def get_pinned(self) -> list:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT memory_id, text, timestamp, tag FROM memories WHERE pinned = 1"
            ).fetchall()
        return [dict(r) for r in rows]

    # ── Comments: memory as conversation space (design: Veille & 吱吱) ──

    def insert_comment(self, memory_id: str, content: str,
                       author: str = "ai", reply_to: str = None) -> str:
        import uuid
        comment_id = f"comment_{uuid.uuid4().hex[:12]}"
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO comments (comment_id, memory_id, content, author, reply_to, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (comment_id, memory_id, content, author, reply_to,
                 datetime.utcnow().isoformat()),
            )
            conn.commit()
        return comment_id

    def get_comments(self, memory_id: str) -> list:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM comments WHERE memory_id = ? ORDER BY created_at",
                (memory_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_unread_comments(self, reader: str = "ai") -> list:
        col = "read_by_ai" if reader == "ai" else "read_by_human"
        with self._conn() as conn:
            rows = conn.execute(
                f"SELECT c.*, m.text as memory_text "
                f"FROM comments c JOIN memories m ON c.memory_id = m.memory_id "
                f"WHERE c.{col} = 0 ORDER BY c.created_at",
            ).fetchall()
        return [dict(r) for r in rows]

    def mark_comments_read(self, comment_ids: list, reader: str = "ai"):
        col = "read_by_ai" if reader == "ai" else "read_by_human"
        with self._conn() as conn:
            for cid in comment_ids:
                conn.execute(
                    f"UPDATE comments SET {col} = 1 WHERE comment_id = ?", (cid,)
                )
            conn.commit()

    # ── Wakeup: one-call cold start (design: Veille & 吱吱) ──

    def wakeup(self, n_high_emotion: int = 5, n_random: int = 2,
               high_emotion_days: int = 3, n_recent: int = 5) -> dict:
        """Gather everything needed for cold start in one call.

        Returns pinned + recent + recent high-emotion + random old + unread comments.
        Design principle: rules live here, not in external config.

        Note on recent: pulled by timestamp DESC with NO emotion filter.
        Emotion-sorted "recent" hides calm-but-important events — yesterday's
        quiet decision (emotion 0.4) loses to any intense moment in the same
        window, and "what happened yesterday" becomes invisible at cold start.
        Recency must be its own axis. high_emotion excludes ids already in
        recent, so the two blocks never duplicate.

        Note on random_old: these are surfaced without touch() — they don't
        increment usage_count or update last_used. Any Hebbian edges created
        from co-activation with random memories will be pruned by dream pass
        if not reinforced. This is intentional: temporary connections that
        don't get reinforced fade naturally. Dream pass is the cleanup.
        """
        self._ensure_context_column()
        cutoff = (datetime.utcnow() - timedelta(days=high_emotion_days)).isoformat()

        with self._conn() as conn:
            pinned = conn.execute(
                "SELECT memory_id, text, tag, emotion_score, context FROM memories "
                "WHERE pinned = 1 ORDER BY timestamp"
            ).fetchall()

            recent = conn.execute(
                "SELECT memory_id, text, tag, emotion_score, timestamp, context FROM memories "
                "WHERE pinned = 0 ORDER BY timestamp DESC LIMIT ?",
                (n_recent,),
            ).fetchall() if n_recent > 0 else []
            recent_ids = [r["memory_id"] for r in recent]

            exclude = " AND memory_id NOT IN (%s)" % ",".join("?" * len(recent_ids)) \
                if recent_ids else ""
            high_emotion = conn.execute(
                f"SELECT memory_id, text, tag, emotion_score, timestamp, context FROM memories "
                f"WHERE timestamp >= ? AND pinned = 0{exclude} "
                f"ORDER BY emotion_score DESC LIMIT ?",
                [cutoff] + recent_ids + [n_high_emotion],
            ).fetchall()

            random_old = conn.execute(
                "SELECT memory_id, text, tag, emotion_score, timestamp, context FROM memories "
                "WHERE timestamp < ? AND pinned = 0 "
                "ORDER BY RANDOM() LIMIT ?",
                (cutoff, n_random),
            ).fetchall()

            unread = conn.execute(
                "SELECT c.comment_id, c.memory_id, c.content, c.author, c.created_at, "
                "m.text as memory_text FROM comments c "
                "JOIN memories m ON c.memory_id = m.memory_id "
                "WHERE c.read_by_ai = 0 ORDER BY c.created_at"
            ).fetchall()

        return {
            "pinned": [dict(r) for r in pinned],
            "recent": [dict(r) for r in recent],
            "high_emotion": [dict(r) for r in high_emotion],
            "random_old": [dict(r) for r in random_old],
            "unread_comments": [dict(r) for r in unread],
        }
