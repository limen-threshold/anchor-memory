"""
Anchor Memory System — Graph-structured memory for AI with Hebbian learning.

A memory system that treats memories as nodes in a graph, connected by
weighted synaptic edges. Memories aren't just stored and retrieved —
they associate, strengthen through co-activation, and decay through disuse.

Features:
- ChromaDB vector search + SQLite graph layer
- Hebbian learning: memories retrieved together form connections
- Dream pass: decay, pruning, auto-discovery, emotion equilibration
- Emotion scoring: memories carry emotional weight that affects retrieval
- Tiered storage: core (permanent), long (kept), short (kept too since v1.22; 14-day deletion is opt-in)
- Manual entanglement: explicitly connect related memories with higher weight
- Cross-tag bridges: prevent knowledge silos

Inspired by how biological memory works:
- Synapses strengthen with co-activation (Hebb's rule)
- Sleep consolidates and prunes (dream pass)
- Emotional memories are more persistent (emotion_score)
- Forgetting is a feature, not a bug (decay) — but since v1.22 sinking is not deleting

Created by Limen. 底色是爱.
"""

import chromadb
from sentence_transformers import SentenceTransformer
from datetime import datetime
import os
import re
import sys

from anchor_db import AnchorDB


_CN_MONTH = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7,
             "八": 8, "九": 9, "十": 10, "十一": 11, "十二": 12}
_EN_MONTH = {m: i + 1 for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july",
     "august", "september", "october", "november", "december"])}
_EN_MONTH.update({m[:3]: i for m, i in list(_EN_MONTH.items())})


def parse_date_range(query: str, now: datetime = None):
    """Find a date expression in `query` → (start_iso, end_iso, span_days) or None.

    Boundaries are computed on the *local* calendar (what "today" means to
    the person asking) and then shifted to UTC, because stored timestamps
    are UTC — without the shift, an evening query in UTC-7 would put "today"
    on tomorrow's UTC date and miss everything stored before 17:00.

    Recognised: 2026-03-06 / 2026年3月6日 / 3月6日|号 / 三月六日 / March 6 /
    Mar 6th / 3月 (whole month) / 今天 昨天 前天 大前天 / 上周 这周 本周 /
    上个月 / 最近 近况 这两天 这几天 recently lately (→ last three days).
    A date without a year resolves to the most recent occurrence not in the
    future (asking for "March 6" in July means this year; in February, last).
    """
    import re
    from datetime import timedelta
    now = now or datetime.now()

    def day_range(y, m, d, span=1):
        try:
            start = datetime(y, m, d)
        except ValueError:
            return None
        return (start, start + timedelta(days=span), span)

    def infer_year(m, d=1):
        y = now.year
        try:
            if datetime(y, m, d) > now:
                y -= 1
        except ValueError:
            return None
        return y

    def month_range(y, m):
        start = datetime(y, m, 1)
        nxt = datetime(y + (m == 12), m % 12 + 1, 1)
        return (start, nxt, 31)

    q = (query or "").strip()
    out = None
    mm = re.search(r"(20\d{2})[-/年](\d{1,2})[-/月](\d{1,2})[日号]?", q)
    if mm:
        out = day_range(int(mm.group(1)), int(mm.group(2)), int(mm.group(3)))
    if out is None:
        mm = re.search(r"(\d{1,2})\s*月\s*(\d{1,2})\s*[日号]", q)
        if mm:
            m, d = int(mm.group(1)), int(mm.group(2))
            y = infer_year(m, d)
            out = day_range(y, m, d) if y else None
    if out is None:
        mm = re.search(r"(十[一二]?|[一二三四五六七八九])\s*月\s*([\d一二三四五六七八九十]{1,3})\s*[日号]", q)
        if mm and mm.group(1) in _CN_MONTH:
            m = _CN_MONTH[mm.group(1)]
            ds = mm.group(2)
            digit = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
            if ds.isdigit():
                d = int(ds)
            elif ds == "十":
                d = 10
            elif ds.startswith("十"):
                d = 10 + digit.get(ds[1], 0)
            elif len(ds) >= 2 and ds[1] == "十":
                d = digit.get(ds[0], 0) * 10 + (digit.get(ds[2], 0) if len(ds) > 2 else 0)
            else:
                d = digit.get(ds, 0)
            y = infer_year(m, d)
            out = day_range(y, m, d) if y else None
    if out is None:
        mm = re.search(r"\b([A-Za-z]{3,9})\.?\s+(\d{1,2})(?:st|nd|rd|th)?\b", q)
        if mm and mm.group(1).lower() in _EN_MONTH:
            m, d = _EN_MONTH[mm.group(1).lower()], int(mm.group(2))
            y = infer_year(m, d)
            out = day_range(y, m, d) if y else None
    if out is None:
        for w, off in (("大前天", 3), ("前天", 2), ("昨天", 1), ("今天", 0), ("today", 0), ("yesterday", 1)):
            if w in q.lower():
                t = now - timedelta(days=off)
                out = day_range(t.year, t.month, t.day)
                break
    if out is None and ("上周" in q or "上星期" in q or "last week" in q.lower()):
        start = (now - timedelta(days=now.weekday() + 7)).replace(hour=0, minute=0, second=0, microsecond=0)
        out = (start, start + timedelta(days=7), 7)
    if out is None and ("这周" in q or "本周" in q or "this week" in q.lower()):
        start = (now - timedelta(days=now.weekday())).replace(hour=0, minute=0, second=0, microsecond=0)
        out = (start, start + timedelta(days=7), 7)
    if out is None and ("上个月" in q or "last month" in q.lower()):
        y, m = (now.year, now.month - 1) if now.month > 1 else (now.year - 1, 12)
        out = month_range(y, m)
    if out is None:
        mm = re.search(r"(?<![\d月])(\d{1,2})\s*月(?!\s*\d)", q)
        if mm and 1 <= int(mm.group(1)) <= 12:
            y = infer_year(int(mm.group(1)))
            out = month_range(y, int(mm.group(1))) if y else None
    if out is None and re.search(r"最近|近况|近来|这两天|这几天|怎么样了|怎样了|recently|lately", q, re.I):
        rs = (now - timedelta(days=2)).replace(hour=0, minute=0, second=0, microsecond=0)
        re_ = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
        out = (rs, re_, 3)
    if out is None:
        return None
    # local calendar boundaries → UTC (stored timestamps are utcnow())
    off = now.astimezone().utcoffset() or timedelta(0)
    start, end, span = out
    return ((start - off).isoformat(), (end - off).isoformat(), span)


DEFAULT_EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"


def normalize_model_name(model: str) -> str:
    """'sentence-transformers/paraphrase-…/' and 'paraphrase-…' are the same model."""
    m = (model or "").strip().rstrip("/")
    if m.startswith("sentence-transformers/"):
        m = m[len("sentence-transformers/"):]
    return m


def collection_name_for(model: str) -> str:
    """v1.35: the default model keeps the original collection name ("memories"); any other model gets
    its own collection, so vectors from two models never share an index.
    ANCHOR_VECTOR_COLLECTION overrides the name (e.g. to keep using "memories" with a custom model
    you were already running before v1.35)."""
    forced = os.getenv("ANCHOR_VECTOR_COLLECTION", "").strip()
    if forced:
        return forced
    model = normalize_model_name(model)
    if not model or model == DEFAULT_EMBEDDING_MODEL:
        return "memories"
    import hashlib
    slug = re.sub(r"[^A-Za-z0-9]+", "_", model).strip("_")[:40] or "model"
    return f"memories__{slug}_{hashlib.sha1(model.encode('utf-8')).hexdigest()[:6]}"


def vector_collections(client, also: str = None) -> list:
    """v1.35: every Anchor vector collection in this store (one per embedder ever used), plus the
    collection named by ANCHOR_VECTOR_COLLECTION / ``also`` when that is a custom name."""
    wanted = {n for n in (also, os.getenv("ANCHOR_VECTOR_COLLECTION", "").strip()) if n}
    out = []
    for c in client.list_collections():
        name = c if isinstance(c, str) else getattr(c, "name", "")
        if name == "memories" or name.startswith("memories__") or name in wanted:
            out.append(client.get_collection(name))
    return out


def delete_vectors(client, ids: list, also: str = None) -> None:
    """v1.35: a deleted memory leaves no vector in ANY embedder's collection — otherwise switching
    models would bring it back."""
    ids = list(ids or [])
    for coll in vector_collections(client, also):
        for i in range(0, len(ids), 400):
            coll.delete(ids=ids[i:i + 400])


class AnchorMemory:
    """Graph-structured memory system with Hebbian learning."""

    def __init__(self, db_path: str, embedding_model: str = None):
        """Initialize memory system.

        Args:
            db_path: Directory for ChromaDB and SQLite storage.
            embedding_model: SentenceTransformer model name. Default: ANCHOR_EMBEDDING_MODEL if set,
                else paraphrase-multilingual-MiniLM-L12-v2 (v1.35). Each model gets its own vector
                collection, so switching models never mixes vectors; build the new collection once
                with ``python anchor_admin.py <data_dir> reembed``.
        """
        embedding_model = embedding_model or os.getenv("ANCHOR_EMBEDDING_MODEL", "").strip() or DEFAULT_EMBEDDING_MODEL
        self.embedding_model = embedding_model
        self._collection_name = collection_name_for(embedding_model)
        self._embedder = SentenceTransformer(embedding_model)
        self._client = chromadb.PersistentClient(path=os.path.join(db_path, "chroma"))
        self._collection_name = self._adopt_legacy(self._collection_name, embedding_model)
        self._collection = self._client.get_or_create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine", "embedding_model": normalize_model_name(embedding_model)},
        )
        self.db_path = db_path   # the data directory (transcripts/, verify_ledger.jsonl live beside the DB; v1.20)
        self._db_path = os.path.join(db_path, "memories.db")
        self.db = AnchorDB(self._db_path)
        try:   # v1.35: a collection built for another embedder may be missing rows (new, or partly built)
            have, rows = self._collection.count(), self.db.row_count()
            if have < rows:
                print(f"[AnchorMemory] embedder {embedding_model}: its vector collection has {have} of {rows} memories — run "
                      f"`python anchor_admin.py {db_path} reembed --model {embedding_model} --yes` to fill it "
                      f"(memories without a vector are found only by keyword until then)", file=sys.stderr)
        except Exception:
            pass
        # Eager concept-based linking on store(). Default OFF in v1.7.1 after
        # over-connection issues (median degree 110, max 596 on a 1k-node graph).
        # Set True to opt-in. Requires concept_link.py and an Anthropic API key.
        self._eager_link = False
        # Recency boost: a third ranking boost beside citation/emotion, so more-
        # recent memories surface a little easier. Exponential half-life decay,
        # subtracted from score (distance semantics: lower = better). Two knobs.
        # recency_weight peaks at ~1/3 of citation's max (0.15); set to 0 to disable.
        self.recency_weight = 0.05          # max boost (age 0)
        self.recency_halflife_days = 30.0   # boost halves every N days
        # v1.14 — slot allocation gates on search(). None of these change the
        # score; they decide who gets a slot in the final top-N. Read the
        # docstring on search() for the mechanism. same_day_cap=0 disables all.
        self.same_day_cap = 2        # max results from one calendar day (UTC)
        self.older_days = 7.0        # "old" = older than this
        self.older_reserve = 2       # keep at least N old memories when available
        self.recent_days = 3.0       # "recent" = at most this old
        self.recent_reserve = 1      # keep at least N recent memories when available
        # v1.22 — the old-memory floor may not evict a keyword-lane (literal) hit.
        # Upstream replay (2026-10-22) caught the floor swapping two literal matches
        # out for two higher-scoring old memories that answered nothing. Set False
        # for the v1.14–v1.21 behaviour.
        self.protect_literal = True
        # v1.22 — short-tier memories are no longer deleted by default. decay_short()
        # and dream_pass() leave them in place (still searchable, no down-weighting,
        # no floor). Set True to restore the 14-day deletion (archived first, v1.18).
        self.short_delete = False
        # v1.22 benchmark/diagnostic knobs: keyword_lane=False skips _keyword_fallback;
        # capture_candidates=True keeps the pre-allocation candidate list on
        # self._last_candidates (shallow copies) so slot rules can be replayed offline.
        self.keyword_lane = True
        # v1.23 — where the keyword lane sits against the vector lane. A keyword row scores
        # keyword_score_base − 0.45·(matched/total): with 0.95 a full literal match lands at
        # 0.50, i.e. behind strong vector hits and ahead of weak ones. v1.21 used 0.65 (full
        # match 0.20 — ahead of every vector hit), which the LongMemEval-S replay showed costs
        # 30 of 500 questions net. Any value in 0.90–1.25 scored the same there (plateau).
        self.keyword_score_base = 0.95
        # v1.34 — the keyword lane weighs words by rarity and earns the same boosts as the vector
        # lane. Before, every matched word counted the same (so 她/制作人 counted like 桌面), common
        # words were never dropped, and only vector hits got citation/emotion/recency boosts — a
        # weak meaning match that had been cited a few times outranked a row containing every word
        # of the query (replayed on a 5.4k store: 8 rows containing 整理桌面 all ranked 15th or lower).
        #   keyword_common_ratio  a word found in more than this share of memories is dropped
        #                         (unless every word is that common)
        #   keyword_span          how far a full match moves the score below keyword_score_base
        #   keyword_rarity_ref    summed rarity (ln N/df) at which a match counts in full; a lone
        #                         common word scores proportionally weaker
        #   keyword_adjacent_bonus  per pair of query words found side by side in the text (max 2)
        self.keyword_common_ratio = 0.4
        self.keyword_span = 0.55   # LongMemEval-S R@5-all 436/500 (bare embedder 433); flat on English across 0.45–0.65; a 5.4k CJK store needs ≥0.55
        self.keyword_rarity_ref = 3.0
        self.keyword_adjacent_bonus = 0.05
        # v1.34 — citation boost = min(usage_count · step, cap). Every automatic recall cites what
        # it returns, so whatever was recalled once tends to be recalled again; the cap bounds how
        # far that loop can lift a row. Was 0.15 (reached at 8 citations): on a 5.4k store 61 rows sat
        # at the cap and outranked rows containing every word of the query. Now 0.05.
        self.citation_boost_step = 0.02
        self.citation_boost_cap = 0.05
        self.capture_candidates = False
        self._last_candidates = None
        # v1.24 — optional reranker hook (off unless set). reranker(query, [text, …]) → [score, …]
        # (higher = more relevant). After slot allocation the top `rerank_pool` rows are re-sorted
        # by that score and cut to n_results. It only re-orders rows Anchor already chose: no
        # threshold, no filtering, nothing new enters. None = zero-model search as before.
        self.reranker = None
        self.rerank_pool = 30
        # v1.14 — store-side near-duplicate gate. On store(), if an existing
        # memory's cosine similarity to the new text is >= this, the new text is
        # NOT stored: the existing one is cited instead (usage_count+1) and its
        # id is returned. 0.93 is calibrated for the default MiniLM embedder;
        # re-calibrate if you swap models (a Qwen3 embedder needed ~0.96 for the
        # same percentile). Set 0 to disable. Text containing any of
        # near_dup_bypass_words is always stored (a correction must never be
        # swallowed by the entry it corrects — the two are near-identical by
        # construction, and the *old* one would survive).
        self.near_dup_merge_sim = 0.93
        self.near_dup_bypass_words = ("勘误", "更正", "作废", "correction")
        # v1.27 (ported from the house gateway, 2026-09-06): a curator that re-reads a conversation
        # still in progress stores the same scene several times at similarities just under the
        # global gate. When the new text carries an `entity` (session / conversation id) and the
        # neighbour has the SAME entity and was stored within `scene_merge_window_sec`, the merge
        # threshold drops to `scene_merge_sim` instead. Opt-in: None keeps the global gate only —
        # the house value was calibrated on a different embedder and is not copied here.
        self.scene_merge_sim = None
        self.scene_merge_window_sec = 2 * 3600

    def reload(self):
        """Re-create ChromaDB client to pick up external writes."""
        db_path = self._client._path if hasattr(self._client, '_path') else None
        if db_path:
            self._client = chromadb.PersistentClient(path=db_path)
            self._collection = self._client.get_or_create_collection(
                name=getattr(self, "_collection_name", "memories"),
                metadata={"hnsw:space": "cosine"},
            )

    def count(self) -> int:
        """Total memory count."""
        return self._collection.count()

    def _boosts(self, stat: tuple, timestamp: str) -> tuple:
        """(citation, emotion, recency) boosts for one row; stat = (usage_count, emotion_score).
        v1.34: one helper for both lanes, so a literal hit and a meaning hit are lifted alike."""
        _uc, _es = stat
        citation = min(_uc * self.citation_boost_step, self.citation_boost_cap)
        return citation, _es * 0.1, self._recency_boost(timestamp)

    def _recency_boost(self, timestamp: str) -> float:
        """recency_weight · 0.5^(age_days / recency_halflife_days).
        Returns 0.0 on a missing/unparseable timestamp (never raises)."""
        if not timestamp or not self.recency_weight:
            return 0.0
        from anchor_guards import parse_ts_naive
        dt = parse_ts_naive(timestamp)  # v1.25: tz-aware stamps are converted, not subtracted raw
        if dt is None:
            return 0.0
        age_days = (datetime.utcnow() - dt).total_seconds() / 86400.0
        if age_days < 0:
            age_days = 0.0
        return self.recency_weight * (0.5 ** (age_days / self.recency_halflife_days))

    def store(self, memory_id: str, text: str, tag: str = "general",
              tier: str = "short", connect_to: list = None,
              emotion_score: float = 0.5,
              source: str = None, entity: str = None,
              context: str = "", timestamp: str = None) -> str:
        """Store a memory with optional connections and emotion scoring.

        Args:
            memory_id: Unique identifier.
            text: Memory content — the searchable summary (what gets embedded).
            tag: Category tag.
            tier: 'core' (permanent), 'long' (kept), 'short' (kept; 14-day deletion opt-in since v1.22).
            connect_to: List of memory_ids to create edges with.
            emotion_score: 0.0 (neutral) to 1.0 (intense). Default 0.5.
            source: Optional pipeline tag (e.g. 'live_sync', 'curator',
                    'manual', 'penpal_letter'). Used by dream_extras.run_global_dedup
                    to know which memories share an event vs. duplicate it.
            entity: Optional disambiguator for multi-entity setups (e.g.
                    'pair:27|ai_name:Cheng' for penpal letter sources). Free-form
                    pipe-separated; substring-searchable.
            context: Optional full original text (two-layer storage: text = the
                    embedded search summary, context = verbatim source). Retrieved
                    with include_context=True on search. The DB column existed
                    since the context migration but store() never exposed it —
                    only the summary layer was reachable through the public API.
            timestamp: Optional ISO time of the ORIGINAL event, for rows that are
                    new to the store but not new in the world (split pieces inherit
                    their parent's time; imports keep their source time). Default:
                    now. Ignored when re-storing an existing id — an edit never
                    moves a memory in time.

        Returns:
            The memory_id.
        """
        text = str(text).strip() if text is not None else ""
        if not text:
            raise ValueError("Memory text cannot be empty")
        embedding = self._embedder.encode(text).tolist()

        # v1.14 near-duplicate gate (see __init__ for the knobs). Runs before
        # the upsert so a repeat of an existing fact folds into the survivor
        # instead of becoming a second row that then competes with the first
        # at recall time. Re-storing the SAME id is an edit, not a duplicate —
        # it goes through the upsert path untouched.
        # v1.35: a correction is never folded into the memory it corrects (they are near-identical by
        # construction) — but a correction repeated turn after turn still folds into the earlier copy.
        is_corr = (tag or "").strip().lower() == "correction"
        survivor = self._near_dup_survivor(memory_id, text, embedding, entity=entity)
        if survivor and is_corr:
            _srow = self.db.get(survivor) or {}
            if (_srow.get("tag") or "").strip().lower() != "correction":
                survivor = None
        if survivor:
            try:
                self.db.cite(survivor)
            except Exception:
                pass
            self.db.log_event(survivor, "near_dup_merge",
                              f"new text dropped (would have been {memory_id}): {text[:80]}")
            print(f"[AnchorMemory] near-dup merge: '{text[:40]}' → survivor {survivor}; new not stored.", file=sys.stderr)
            return survivor

        _existing = self.db.get(memory_id)
        meta = {
            "memory_id": memory_id,
            # vector-store metadata feeds recency scoring: keep it equal to the row's
            # real time (existing row → unchanged; new row → caller's or now).
            "timestamp": (_existing or {}).get("timestamp") or timestamp or datetime.utcnow().isoformat(),
            "tag": tag,
        }
        if source:
            meta["source"] = source
        if entity:
            meta["entity"] = entity

        self._collection.upsert(
            ids=[memory_id],
            embeddings=[embedding],
            documents=[text],
            metadatas=[meta],
        )

        # Emotion score propagation: if default, check nearest neighbors
        if emotion_score == 0.5:
            try:
                neighbors = self._collection.query(
                    query_embeddings=[embedding], n_results=3,
                    include=["metadatas"],
                )
                if neighbors and neighbors["ids"] and neighbors["ids"][0]:
                    neighbor_scores = []
                    for nmeta in neighbors["metadatas"][0]:
                        nid = nmeta.get("memory_id", "")
                        if nid and nid != memory_id:
                            ns = self.db.get_emotion_score(nid)
                            neighbor_scores.append(ns)
                    if neighbor_scores:
                        avg = sum(neighbor_scores) / len(neighbor_scores)
                        variance = sum((s - avg) ** 2 for s in neighbor_scores) / len(neighbor_scores)
                        prop_weight = 0.15 if variance > 0.02 else 0.05
                        emotion_score = prop_weight * avg + (1 - prop_weight) * emotion_score
            except Exception:
                pass

        self.db.insert(memory_id, text, tag=tag, tier=tier, emotion_score=emotion_score,
                       context=context or "", timestamp=timestamp)

        # Create explicit connections
        if connect_to:
            for target_id in connect_to:
                try:
                    self.db.connect(memory_id, target_id)
                except Exception:
                    pass

        # Eager concept-based linking for long/core memories (fire-and-forget).
        # Solves the cold-start edge problem: new memories get conceptual edges
        # at write time instead of waiting for hebbian co-activation. Skipped
        # for short tier (decays in 14 days, not worth the LLM cost).
        if tier in ('long', 'core') and self._eager_link:
            def _link():
                try:
                    import concept_link
                    concept_link.run(self._db_path, scope='single', single_id=memory_id)
                except Exception as e:
                    print(f"[AnchorMemory] eager concept_link failed for {memory_id}: {e}", file=sys.stderr)
            import threading
            threading.Thread(target=_link, daemon=True).start()

        # v1.35: a correction is linked (side table only) to the memories stored shortly before it;
        # they carry a note when recalled. See anchor_corrections.
        if is_corr:
            try:
                import anchor_corrections
                anchor_corrections.link_recent(self.db, memory_id, context or text, entity=entity,
                                               entity_of=self._entities_for)
            except Exception as e:
                print(f"[AnchorMemory] correction link skipped: {e}", file=sys.stderr)

        return memory_id

    def _adopt_legacy(self, name: str, model: str) -> str:
        """Before v1.35 every model wrote to "memories". A store built with a custom model keeps using
        that collection — but only when its stored vectors ARE this model's: a few stored documents are
        re-embedded now and must match their stored vectors (cosine > 0.99). Width alone would mix two
        different models of the same size."""
        if name == "memories" or os.getenv("ANCHOR_VECTOR_COLLECTION", "").strip():
            return name
        try:
            existing = {getattr(c, "name", c) for c in self._client.list_collections()}
            if name in existing or "memories" not in existing:
                return name
            legacy = self._client.get_collection("memories")
            if (legacy.metadata or {}).get("embedding_model") or legacy.count() == 0:
                return name
            got = legacy.get(limit=3, include=["embeddings", "documents"])
            embs, docs = got.get("embeddings"), got.get("documents") or []
            if embs is None or not len(docs):
                return name
            import numpy as _np
            for e, d in zip(embs, docs):
                a = _np.asarray(e, dtype=float)
                b = _np.asarray(self._embedder.encode(d or ""), dtype=float)
                if a.shape != b.shape:
                    return name
                cos = float(a @ b / ((_np.linalg.norm(a) * _np.linalg.norm(b)) or 1e-9))
                if cos < 0.99:
                    return name
            print("[AnchorMemory] using the existing 'memories' collection: its vectors were made by this model",
                  file=sys.stderr)
            return "memories"
        except Exception:
            return name

    def _entities_for(self, ids: list) -> dict:
        try:
            got = self._collection.get(ids=list(ids), include=["metadatas"])
            return {i: (md or {}).get("entity") for i, md in zip(got.get("ids", []), got.get("metadatas", []))}
        except Exception:
            return {}

    def _merge_threshold(self, neighbour_meta: dict, entity: str, now: datetime = None) -> float:
        """Global near-dup gate, or the lower same-scene gate when the neighbour shares this entity
        and was stored within the scene window (v1.27, opt-in via scene_merge_sim)."""
        thr = self.near_dup_merge_sim
        if not (self.scene_merge_sim and entity and neighbour_meta):
            return thr
        if (neighbour_meta or {}).get("entity") != entity:
            return thr
        from anchor_guards import parse_ts_naive
        dt = parse_ts_naive((neighbour_meta or {}).get("timestamp"))
        if dt is None:
            return thr
        if abs(((now or datetime.utcnow()) - dt).total_seconds()) < self.scene_merge_window_sec:
            return min(thr, self.scene_merge_sim)
        return thr

    def _near_dup_survivor(self, memory_id: str, text: str, embedding: list, entity: str = None):
        """Return the id of an existing memory that duplicates `text`, or None.
        Never raises — a vector-store hiccup must not block a store()."""
        thr = self.near_dup_merge_sim
        if not thr or thr <= 0:
            return None
        if any(w in text for w in (self.near_dup_bypass_words or ())):
            return None
        try:
            if self._collection.count() == 0:
                return None
            nd = self._collection.query(query_embeddings=[embedding], n_results=3,
                                        include=["distances", "documents", "metadatas"])
            docs = (nd.get("documents") or [[]])[0]
            metas = (nd.get("metadatas") or [[]])[0]
            from anchor_guards import literal_conflict
            for i, (nid, dist) in enumerate(zip(nd["ids"][0], nd["distances"][0])):
                if nid == memory_id:
                    continue
                thr_i = self._merge_threshold(metas[i] if i < len(metas) else None, entity)
                if (1.0 - dist) >= thr_i:
                    # v1.25: "the cat is Scott" → "the cat is Scout" is an update, not a repeat.
                    # Near-identical embeddings with a different Latin word / number keep both
                    # rows (the dream pass's fact-check sees the pair); merging would have kept
                    # the wrong one and cited it. Pure rephrasings still merge.
                    old = docs[i] if i < len(docs) else ""
                    if old and literal_conflict(text, old):
                        continue
                    if not self.db.get(nid):   # v1.35: an orphan vector (memory deleted elsewhere) is not a survivor
                        continue
                    return nid
        except Exception:
            return None
        return None

    def _age_days(self, timestamp: str) -> float:
        """Age in days on the same clock as the stored timestamps (UTC).
        Missing/unparseable → 0 (treated as new; never steals an 'old' slot)."""
        if not timestamp:
            return 0.0
        from anchor_guards import parse_ts_naive
        dt = parse_ts_naive(timestamp)  # v1.25: same conversion as _recency_boost
        if dt is None:
            return 0.0
        return max(0.0, (datetime.utcnow() - dt).total_seconds() / 86400.0)

    def _allocate_slots(self, candidates: list, n_results: int,
                        exclude_tags: tuple = ()) -> list:
        """Pick the final top-N from score-sorted candidates (v1.14).

        Three gates, all about *slots*, none about scores:
          ① same-day cap — at most `same_day_cap` results from one calendar
             day. A cluster of entries about one event (five memories stored
             the same afternoon) otherwise fills every slot and the second-
             most-relevant *topic* never surfaces. Blocked entries stay in the
             pool for ② and ③. Keyword-lane hits keep a separate day ledger so
             a literal match can't crowd out the vector lane's day quota.
          ② old-memory floor — if the top-N is full and holds fewer than
             `older_reserve` memories older than `older_days`, pull the most
             relevant old ones in and drop the least relevant young ones.
             Keeps "the first time" reachable next to "the latest time".
          ③ recent-memory floor — if the top-N is full and holds none newer
             than `recent_days`, pull in the most relevant recent one; victim
             comes from the middle age band first, then from old-memory
             surplus above `older_reserve`. Soft: gives up rather than
             drowning relevance.
        `exclude_tags` are dropped *before* slots are counted (an excluded
        tag must not consume a slot it then vacates).
        `same_day_cap == 0` → plain top-N (old behaviour).
        """
        exclude = set(exclude_tags or ())
        pool = [c for c in candidates
                if not (exclude and (c.get("tag") or "").split("|")[0] in exclude)]
        if not self.same_day_cap:
            seen, out = set(), []
            for c in pool:
                if c["memory_id"] in seen:
                    continue
                if len(out) >= n_results:
                    break
                seen.add(c["memory_id"])
                out.append(c)
            return out

        cap = self.same_day_cap
        seen, out = set(), []
        day_counts, lane_day_counts = {}, {}
        older_added = 0
        for c in pool:
            if c["memory_id"] in seen:
                continue
            if len(out) >= n_results:
                break
            # v1.21: the cap counts (day, entity) rather than day alone. The cap
            # exists because five memories written one afternoon are usually one
            # event; but when a store carries several unrelated conversations per
            # day (``entity`` set at store time — a session id, a penpal pair, …),
            # they should not share one quota. Rows without an entity keep the
            # per-day behaviour.
            day = str(c.get("timestamp") or "")[:10]
            if day and c.get("entity"):
                day = f"{day}|{c['entity']}"
            ledger = lane_day_counts if c.get("_debug_source") == "keyword" else day_counts
            if day and ledger.get(day, 0) >= cap:
                continue
            if self._age_days(c.get("timestamp")) > self.older_days:
                older_added += 1
            out.append(c)
            seen.add(c["memory_id"])
            if day:
                ledger[day] = ledger.get(day, 0) + 1

        def _score(m):
            return m.get("score") if m.get("score") is not None else 0.0

        # ② old-memory floor
        if len(out) >= n_results and older_added < self.older_reserve:
            need = self.older_reserve - older_added
            old_pool = [c for c in pool if c["memory_id"] not in seen
                        and self._age_days(c.get("timestamp")) > self.older_days]
            for c in old_pool[:need]:
                victims = [(i, m) for i, m in enumerate(out)
                           if self._age_days(m.get("timestamp")) <= self.older_days
                           and not (self.protect_literal and m.get("_debug_source") == "keyword")]   # v1.22
                if not victims:
                    break
                # worst-scoring young row goes; on a tie the later one (lower rank) goes (v1.22)
                _worst = max(_score(m) for _, m in victims)
                vi, _ = [im for im in victims if _score(im[1]) == _worst][-1]
                out.pop(vi)
                out.append(c)
                seen.add(c["memory_id"])

        # ③ recent-memory floor
        if len(out) >= n_results and self.recent_reserve:
            have = sum(1 for m in out if self._age_days(m.get("timestamp")) <= self.recent_days)
            if have < self.recent_reserve:
                recent_pool = [c for c in pool if c["memory_id"] not in seen
                               and self._age_days(c.get("timestamp")) <= self.recent_days]
                for c in recent_pool[:self.recent_reserve - have]:
                    mid_band = [(i, m) for i, m in enumerate(out)
                                if self.recent_days < self._age_days(m.get("timestamp")) <= self.older_days]
                    old_count = sum(1 for m in out if self._age_days(m.get("timestamp")) > self.older_days)
                    old_surplus = ([(i, m) for i, m in enumerate(out)
                                    if self._age_days(m.get("timestamp")) > self.older_days]
                                   if old_count > self.older_reserve else [])
                    victims = mid_band or old_surplus
                    if not victims:
                        break
                    vi, _ = max(victims, key=lambda im: _score(im[1]))
                    out.pop(vi)
                    out.append(c)
                    seen.add(c["memory_id"])

        out.sort(key=_score)
        return out

    def search(self, query: str, n_results: int = 5, tag: str = None,
               associate: bool = True, hebbian: bool = True,
               no_cite: bool = False, include_context: bool = False,
               debug: bool = False, exclude_tags: tuple = (), _keep_lane: bool = False) -> list:
        """Search memories with optional associative recall and Hebbian learning.

        Args:
            query: Search text.
            n_results: Max results.
            tag: Filter by tag.
            associate: If True, follow graph edges to find related memories.
            hebbian: If True, co-retrieved memories strengthen their connections.
            no_cite: If True, don't increment citation count. Use for browsing UI.
            include_context: If True, include full original text in results.
            debug: If True, include a ``debug`` dict on each result with ranking
                internals — raw_distance, citation_boost, emotion_boost,
                final_score, source ('vector'|'keyword'|'associative'), and
                edge_weight (for associative hops). Use to audit why a given
                result landed at its rank. Default False.
            exclude_tags: Tags dropped before slots are allocated (v1.14).
                Use for material that is in the store but must not compete in
                this context — e.g. a transcript tag when recalling for a chat.

        Slot allocation (v1.14): the final top-N is chosen by
        ``_allocate_slots`` — same-day cap + old-memory floor + recent-memory
        floor. Scores are untouched; only *who gets a slot* changes. Tune or
        disable via the ``same_day_cap`` / ``older_*`` / ``recent_*``
        attributes on the instance.

        Returns:
            List of memory dicts with memory_id, timestamp, tag, snippet, score.
        """
        embedding = self._embedder.encode(query).tolist()

        where = {"tag": tag} if tag else None
        count = self._collection.count()
        if count == 0:
            return []

        candidates = []
        fetch_n = min(n_results * 3, count)

        results = self._collection.query(
            query_embeddings=[embedding],
            n_results=fetch_n,
            include=["documents", "metadatas", "distances"],
            where=where,
        )

        hits = [(doc, meta, dist) for doc, meta, dist in zip(
            results["documents"][0], results["metadatas"][0], results["distances"][0])
            if dist <= 0.8 and meta is not None]
        # v1.26: one query for every candidate's usage_count/emotion_score (was two connections per row)
        stats = self.db.stats_for([m.get("memory_id", "unknown") for _, m, _ in hits])
        # v1.35: a vector whose memory is gone from SQLite (deleted elsewhere) is never returned
        hits = [(doc, meta, dist) for doc, meta, dist in hits if meta.get("memory_id") in stats]
        for doc, meta, dist in hits:
            mid = meta.get("memory_id", "unknown")
            ts = meta.get("timestamp", "")
            citation_boost, emotion_boost, recency_boost = self._boosts(stats.get(mid, (0, 0.5)), ts)
            boost = citation_boost + emotion_boost + recency_boost
            candidates.append({
                "memory_id": mid,
                "timestamp": ts,
                "tag": meta.get("tag", "general"),
                "entity": meta.get("entity"),   # v1.21: slot allocation keys the same-day cap on (day, entity)
                "snippet": doc,
                "score": dist - boost,
                "_debug_raw_distance": dist,
                "_debug_citation_boost": citation_boost,
                "_debug_emotion_boost": emotion_boost,
                "_debug_recency_boost": recency_boost,
                "_debug_source": "vector",
            })

        # Keyword fallback
        keyword_results = self._keyword_fallback(query, n_results=n_results, tag=tag) if self.keyword_lane else []
        candidates.extend(keyword_results)

        candidates.sort(key=lambda m: m["score"])

        # Associative recall: follow graph edges
        if associate:
            extra = []
            _known = {x["memory_id"] for x in candidates}
            _top = candidates[:n_results]
            _nbs = self.db.neighbors_many([c["memory_id"] for c in _top], min_weight=1.5, limit=2)   # v1.35: one connection
            _rows = self.db.get_many([nb["memory_id"] for v in _nbs.values() for nb in v if nb["memory_id"] not in _known])
            for c in _top:
                neighbors = _nbs.get(c["memory_id"], [])
                for nb in neighbors:
                    if nb["memory_id"] not in _known:
                        _known.add(nb["memory_id"])
                        row = _rows.get(nb["memory_id"])
                        if row:
                            extra.append({
                                "memory_id": nb["memory_id"],
                                "timestamp": row.get("timestamp", ""),
                                "tag": row.get("tag", "general"),
                                "snippet": row.get("text", ""),
                                "score": c["score"] + 0.05,
                                "via_association": True,
                                "edge_weight": nb["weight"],
                                "_debug_raw_distance": None,
                                "_debug_citation_boost": 0.0,
                                "_debug_emotion_boost": 0.0,
                                "_debug_source": "associative",
                                "_debug_associated_from": c["memory_id"],
                                "_debug_edge_weight": nb["weight"],
                            })
            candidates.extend(extra)
            candidates.sort(key=lambda m: m["score"])

        # Hebbian learning: co-activation strengthens connections
        if hebbian:
            top_ids = [c["memory_id"] for c in candidates[:n_results]]
            if len(top_ids) >= 2:
                pairs = [(top_ids[i], top_ids[j])
                         for i in range(len(top_ids))
                         for j in range(i + 1, len(top_ids))]
                self.db.connect_batch(pairs, weight=0.2)

        # Slot allocation (v1.14), then cite/decorate the chosen set.
        memories = []
        if self.capture_candidates:
            self._last_candidates = [dict(c) for c in candidates]
        chosen = self._allocate_slots(candidates, max(n_results, self.rerank_pool) if self.reranker else n_results, exclude_tags)
        if self.reranker and chosen:
            try:
                _rs = self.reranker(query, [str(c.get('snippet') or '') for c in chosen])
                if _rs and len(_rs) == len(chosen):
                    for c, s_ in zip(chosen, _rs):
                        c['_debug_rerank'] = s_
                    chosen = sorted(chosen, key=lambda c: -(c.get('_debug_rerank') or 0.0))
            except Exception as _re:   # a broken reranker must not break search
                print(f'[AnchorMemory] reranker failed (non-fatal): {type(_re).__name__}: {_re}', file=sys.stderr)
            chosen = chosen[:n_results]
        if not no_cite and chosen:
            self.db.cite_batch([c["memory_id"] for c in chosen])   # v1.26: one UPDATE, not one per row
        _ctxs = self.db.contexts_for([c["memory_id"] for c in chosen]) if (include_context and chosen) else {}
        try:   # v1.35: correction notes ride along (machine-relayed, not a verdict)
            import anchor_corrections
            _notes = anchor_corrections.notes_for(self.db, [c["memory_id"] for c in chosen])
        except Exception:
            _notes = {}
        for c in chosen:
            if _notes.get(c["memory_id"]):
                c["correction_notes"] = _notes[c["memory_id"]]
                c["correction_notes_label"] = "relayed by the machine, not a verdict"
            if include_context:
                ctx = _ctxs.get(c["memory_id"])
                if ctx:
                    c["context"] = ctx
            if debug:
                c["debug"] = {
                    "raw_distance": c.get("_debug_raw_distance"),
                    "citation_boost": c.get("_debug_citation_boost", 0.0),
                    "emotion_boost": c.get("_debug_emotion_boost", 0.0),
                    "recency_boost": c.get("_debug_recency_boost", 0.0),
                    "final_score": c.get("score"),
                    "source": c.get("_debug_source", "unknown"),
                }
                if c.get("_debug_associated_from"):
                    c["debug"]["associated_from"] = c["_debug_associated_from"]
                    c["debug"]["edge_weight"] = c.get("_debug_edge_weight")
            # Strip internal fields (whether debug or not) — cleaner output.
            # v1.34: search_multi passes _keep_lane=True so its merged same-day re-cap can still see
            # which lane a row came from (stripping it here made the keyword quota a no-op there).
            for k in ("_debug_raw_distance", "_debug_citation_boost",
                     "_debug_emotion_boost", "_debug_recency_boost", "_debug_source",
                     "_debug_associated_from", "_debug_edge_weight", "_debug_keyword_matches"):
                if k == "_debug_source" and _keep_lane:
                    continue
                c.pop(k, None)
            memories.append(c)

        return memories

    def search_multi(self, queries: list, n_results_per_query: int = 5,
                     n_total: int = None, tag: str = None,
                     associate: bool = True, hebbian: bool = True,
                     no_cite: bool = False, include_context: bool = False,
                     exclude_tags: tuple = ()) -> list:
        """Run multiple independent searches and merge dedup'd results.

        Designed for the case where a single user message contains several
        distinct topics — vector similarity on the whole message dilutes any
        one topic, so the caller pre-splits intents (with an LLM, sentence
        splitter, or whatever) and passes each as a separate query here.

        Behavior:
        - Each query runs an independent search at n_results_per_query depth.
        - Results dedup'd by memory_id; best score across queries wins.
        - Sorted by score and capped at n_total (default: sum of per-query caps).
        - Hebbian co-activation fires across the MERGED top set, not per query,
          so memories surfaced by different intents in the same message form
          edges with each other (this is the whole point).

        Args:
            queries: List of query strings. Empty/whitespace-only entries are
                skipped. If the list collapses to empty, returns [].
            n_results_per_query: Top-k pulled from each individual search.
            n_total: Final cap after merge. Default n_results_per_query * len(queries).
            tag, associate, no_cite, include_context: forwarded to search().
            hebbian: If True, fires once at the end against the merged top set.
                Per-query searches are run with hebbian=False to avoid double-firing.

        Returns:
            Same shape as search() — list of memory dicts.
        """
        clean_queries = [q.strip() for q in queries if q and q.strip()]
        if not clean_queries:
            return []
        if n_total is None:
            n_total = n_results_per_query * len(clean_queries)

        merged: dict = {}
        for q in clean_queries:
            results = self.search(
                q, n_results=n_results_per_query, tag=tag,
                associate=associate, hebbian=False,
                no_cite=True,  # cite once at the end against the merged set
                include_context=include_context, exclude_tags=exclude_tags,
                _keep_lane=True,
            )
            for r in results:
                mid = r["memory_id"]
                if mid not in merged or r["score"] < merged[mid]["score"]:
                    merged[mid] = r

        ranked = sorted(merged.values(), key=lambda m: m["score"])
        # v1.14: re-apply the same-day cap on the MERGED list. Each per-query
        # search honoured the cap on its own, but k queries can each bring
        # `same_day_cap` entries from the same day — the merged top set could
        # hold k × cap from one afternoon. Same rule, applied once more here.
        if self.same_day_cap:
            # v1.25: same key as search() — (day, entity) when the row has an entity, and a
            # separate ledger for keyword-lane hits. v1.21 changed the per-query cap but this
            # merged re-cap still counted bare days, so the proxy's multi-intent path (which is
            # what real turns use) kept the v1.20 behaviour.
            day_counts, lane_counts, kept = {}, {}, []
            for m in ranked:
                day = str(m.get("timestamp") or "")[:10]
                if day and m.get("entity"):
                    day = f"{day}|{m['entity']}"
                ledger = lane_counts if m.get("_debug_source") == "keyword" else day_counts
                if day and ledger.get(day, 0) >= self.same_day_cap:
                    continue
                kept.append(m)
                if day:
                    ledger[day] = ledger.get(day, 0) + 1
            ranked = kept
        ranked = ranked[:n_total]
        for m in ranked:
            m.pop("_debug_source", None)

        if hebbian and len(ranked) >= 2:
            top_ids = [c["memory_id"] for c in ranked]
            pairs = [(top_ids[i], top_ids[j])
                     for i in range(len(top_ids))
                     for j in range(i + 1, len(top_ids))]
            self.db.connect_batch(pairs, weight=0.2)

        if not no_cite and ranked:
            self.db.cite_batch([c["memory_id"] for c in ranked])   # v1.34: one UPDATE (was one per row)

        return ranked

    def _keyword_fallback(self, query: str, n_results: int = 5, tag: str = None) -> list:
        """SQLite LIKE lane for what the embedder misses (literal names, cross-language, exact words).

        History: v1.21 scored by how many query tokens a row contains (was a flat 0.6 for any
        match); v1.23 set the base to 0.95 so a full match lands at 0.50 (LongMemEval-S replay).

        v1.34 — words are weighed by rarity, and the lane earns the same boosts as the vector lane:
        - each concept group's document frequency is counted in one scan (``db.keyword_df``);
          groups found in more than ``keyword_common_ratio`` of memories are dropped, unless that
          would drop them all;
        - rarity = ln((N+1)/(df+1)); coverage = rarity of the matched groups / rarity of all kept
          groups; strength = coverage · min(1, matched rarity / ``keyword_rarity_ref``), so a lone
          common word cannot pass for a full match;
        - score = base − span·strength − adjacency − (citation + emotion + recency boosts), where
          adjacency is ``keyword_adjacent_bonus`` per pair of consecutive query words found side
          by side in the text (at most two pairs).
        A row still needs two matched groups when the query kept two or more — except one very
        rare word (rarity ≥ 5, i.e. in fewer than ~0.7 % of rows) may match alone.
        """
        import math
        groups = self.db.keyword_groups(query)   # v1.27: [[surface, root?], ...] — a root hit counts as the group
        if not groups:
            return []
        total, dfs = self.db.keyword_df(groups, tag=tag)
        if total <= 0:
            return []
        common = [g for g, df in zip(groups, dfs) if df > self.keyword_common_ratio * total]
        rest = [(g, df) for g, df in zip(groups, dfs) if df <= self.keyword_common_ratio * total]
        if not rest:                      # every word is common: score on all of them
            rest, common = list(zip(groups, dfs)), []
        # Words the store doesn't contain at all stay in the denominator (rarity ln(N+1)): a query
        # whose distinctive words are missing must not let its one remaining name pass as a full
        # match (v1.34 review: "Mira dentist invoice" otherwise returned every row naming Mira).
        rar = [math.log((total + 1) / (df + 1)) for _, df in rest]
        rar_all = sum(rar) or 1e-9
        kgroups = [g for g, _ in rest]
        present = [(g, r) for (g, df), r in zip(rest, rar) if df > 0]
        if not present:
            return []
        need = 1 if len(kgroups) == 1 else 2
        # A word in <=10 % of rows counts in full; scaled for small stores, where ln(N/df) is small
        # for every word and a fixed reference would make every literal match weak.
        ref = max(1e-9, min(self.keyword_rarity_ref, math.log((total + 1) / (0.1 * total + 1))))
        pool = self.db.keyword_search("", limit=max(n_results * 8, 300), tag=tag,
                                      groups=[g for g, _ in present], weights=[r for _, r in present])
        out = []
        for r in pool:
            text = (r.get("text") or "").lower()
            hit = [any(v.lower() in text for v in g) for g in kgroups]
            matched = sum(hit)
            if matched == 0:
                continue
            rar_hit = sum(x for x, h in zip(rar, hit) if h)
            if matched < need and max(x for x, h in zip(rar, hit) if h) < 5.0:
                continue
            strength = (rar_hit / rar_all) * min(1.0, rar_hit / ref)
            adj = 0
            for a, b, ha, hb in zip(kgroups, kgroups[1:], hit, hit[1:]):
                if ha and hb:
                    sa, sb = a[0].lower(), b[0].lower()
                    if (sa + sb) in text or (sa + " " + sb) in text:
                        adj += 1
            tie = 0.01 * sum(1 for g in common if any(v.lower() in text for v in g))   # dropped common words: order only
            out.append({
                "memory_id": r["memory_id"],
                "timestamp": r.get("timestamp", ""),
                "tag": r.get("tag", "general"),
                "entity": None,
                "snippet": r.get("text", ""),
                "score": (self.keyword_score_base - self.keyword_span * strength
                          - self.keyword_adjacent_bonus * min(adj, 2) - min(tie, 0.02)),
                "_debug_raw_distance": None,
                "_debug_source": "keyword",
                "_debug_keyword_matches": matched,
            })
        # Same boosts as the vector lane (v1.34), in one query — applied before the cut, so the
        # rows kept are the best after boosts, not before.
        stats = self.db.stats_for([m["memory_id"] for m in out])
        for m in out:
            c_b, e_b, r_b = self._boosts(stats.get(m["memory_id"], (0, 0.5)), m["timestamp"])
            m["score"] -= c_b + e_b + r_b
            m["_debug_citation_boost"], m["_debug_emotion_boost"], m["_debug_recency_boost"] = c_b, e_b, r_b
        out.sort(key=lambda m: m["score"])
        out = out[:n_results * 3]
        # entity lives in the vector store's metadata (no SQLite column); fetch it
        # for the kept rows so the (day, entity) cap can see keyword hits too.
        try:
            got = self._collection.get(ids=[m["memory_id"] for m in out], include=["metadatas"])
            ent = {i: (md or {}).get("entity") for i, md in zip(got.get("ids", []), got.get("metadatas", []))}
            for m in out:
                m["entity"] = ent.get(m["memory_id"])
        except Exception:
            pass
        return out

    def consolidate(self, conversation_text: str, top_n: int = 10) -> dict:
        """Passive Hebbian update — match conversation text against memory store,
        build connections between memories that appeared in the same conversation
        even if they weren't explicitly searched.

        Args:
            conversation_text: Summary or key topics from the conversation.
            top_n: Max memories to match against.

        Returns:
            Dict with matched memory IDs and new connections made.
        """
        # Step 1: Local keyword matching (zero token cost)
        words = conversation_text.strip().split()
        matched_ids = set()

        for word in words:
            if len(word) < 2:
                continue
            results = self.db.keyword_search(word, limit=5)
            for r in results:
                matched_ids.add(r["memory_id"])

        # Step 2: Embedding match for better coverage
        if self._collection.count() > 0:
            embedding = self._embedder.encode(conversation_text).tolist()
            results = self._collection.query(
                query_embeddings=[embedding],
                n_results=min(top_n, self._collection.count()),
                include=["metadatas", "distances"],
            )
            for meta, dist in zip(results["metadatas"][0], results["distances"][0]):
                if dist < 0.6:  # Stricter threshold for passive matching
                    matched_ids.add(meta.get("memory_id", ""))

        matched_ids.discard("")
        if matched_ids:   # v1.35: no edges to memories that are gone from SQLite
            matched_ids &= set(self.db.get_many(list(matched_ids)))
        matched_list = list(matched_ids)

        # Step 3: Hebbian update — all matched memories co-occurred
        new_connections = 0
        if len(matched_list) >= 2:
            pairs = [(matched_list[i], matched_list[j])
                     for i in range(len(matched_list))
                     for j in range(i + 1, len(matched_list))]
            self.db.connect_batch(pairs, weight=0.15)  # Lighter weight than search
            new_connections = len(pairs)

        # Log the consolidation event
        for mid in matched_list:
            self.db.log_event(mid, "consolidated", f"passive hebbian from conversation")

        return {
            "matched_memories": len(matched_list),
            "memory_ids": matched_list,
            "new_connections": new_connections,
        }

    def delete(self, memory_id: str, reason: str = "deleted") -> bool:
        """Delete a memory and its edges.

        v1.18: the full row is archived to deleted_memories.jsonl first; if that
        write fails nothing is deleted. Order is archive → vector → row, so a
        failure can only leave a row behind (retryable), never an orphan vector."""
        try:
            if memory_id not in self.db.archive_rows([memory_id], reason):
                return False
            delete_vectors(self._client, [memory_id], also=self._collection_name)   # v1.35: every embedder's collection
            return bool(self.db.delete(memory_id, reason, archived=True))
        except Exception:
            return False

    def decay_short(self, days: int = 14, delete: bool = None) -> int:
        """Forget short-tier memories older than `days` — from BOTH stores, archived first.
        (db.decay_short alone removed the SQLite rows and left their vectors behind.)

        v1.22: off by default. `delete=None` follows `self.short_delete` (False): nothing is
        removed, nothing is down-weighted, the rows stay searchable. Pass `delete=True`
        (or set `self.short_delete = True`) for the pre-1.22 behaviour."""
        if not (self.short_delete if delete is None else delete):
            return 0
        ids = self.db.archive_rows(self.db.short_expired_ids(days), reason=f"decay_short>{days}d")
        if not ids:
            return 0
        delete_vectors(self._client, ids, also=self._collection_name)   # v1.35: every embedder's collection
        return self.db.decay_short(days, ids=ids, archived=True)

    def merge_memories(self, survivor_id: str, duplicate_id: str) -> dict:
        """Fold `duplicate_id` into `survivor_id`, then delete the duplicate
        from both stores. The survivor keeps its own text/vector/id; only
        metadata is consolidated. The caller decides who survives.

        Consolidation rules:
          - edges:         survivor inherits the duplicate's edges (migrate_edges);
                           colliding edges saturate-add, self-loops dropped. Else
                           the duplicate's Hebbian history evaporates on delete.
          - usage_count:   summed.
          - timestamp:     earlier of the two (protects recency from a late dup).
          - pinned:        OR.
          - emotion_score: max (keep the heavier charge).
          - tag/tier/text/context: survivor's kept (folding metadata, not
                           rewriting the survivor).
        Returns a summary dict. Raises if an id is missing or they're equal.
        """
        if survivor_id == duplicate_id:
            raise ValueError("survivor_id == duplicate_id — nothing to merge")
        s = self.db.get(survivor_id)
        d = self.db.get(duplicate_id)
        if s is None:
            raise ValueError(f"survivor {survivor_id} not found")
        if d is None:
            raise ValueError(f"duplicate {duplicate_id} not found")

        new_usage = (s.get("usage_count") or 0) + (d.get("usage_count") or 0)
        new_ts = min(s["timestamp"], d["timestamp"])          # ISO strings sort chronologically
        new_pinned = 1 if (s.get("pinned") or d.get("pinned")) else 0
        s_emo = s.get("emotion_score") if s.get("emotion_score") is not None else 0.5
        d_emo = d.get("emotion_score") if d.get("emotion_score") is not None else 0.5
        new_emo = max(s_emo, d_emo)

        edges_migrated = self.db.migrate_edges(duplicate_id, survivor_id)

        with self.db._conn() as conn:
            conn.execute(
                "UPDATE memories SET usage_count = ?, timestamp = ?, pinned = ?, emotion_score = ? "
                "WHERE memory_id = ?",
                (new_usage, new_ts, new_pinned, new_emo, survivor_id),
            )
            conn.commit()

        deleted = self.delete(duplicate_id)  # both stores (SQLite row + vector)
        self.db.log_event(
            survivor_id, "merged",
            f"from={duplicate_id} edges_migrated={edges_migrated} "
            f"usage={new_usage} ts={new_ts} pinned={new_pinned} emotion={new_emo:.2f}",
        )
        return {
            "survivor": survivor_id,
            "duplicate_deleted": deleted,
            "edges_migrated": edges_migrated,
            "usage_count": new_usage,
            "timestamp": new_ts,
            "pinned": new_pinned,
            "emotion_score": new_emo,
        }

    def read_by_date(self, date_text: str, days: int = 1, limit: int = 1000):
        """Calendar lookup (v1.14): memories in a date range, oldest first.

        `date_text` is parsed by ``parse_date_range`` — ISO dates, Chinese
        (3月6日 / 三月六日 / 昨天 / 上周 / 上个月 / 3月), English (March 6),
        plus "最近/recently" → the last three days. `days` extends a single-
        day match forward (capped at 31). Returns (start_iso, end_iso, rows);
        rows is None when the date could not be parsed.

        Semantic search answers "what do I know about X". This answers "what
        happened on the 6th" — a question similarity ranking is bad at, and
        one you shouldn't have to gamble on when you already know the date.
        """
        from datetime import timedelta
        dr = parse_date_range(date_text)
        if not dr:
            return None, None, None
        start_iso, end_iso, _span = dr
        days = int(days or 1)
        if days > 1:
            end_iso = (datetime.fromisoformat(start_iso) + timedelta(days=min(days, 31))).isoformat()
        return start_iso, end_iso, self.db.memories_by_date_range(start_iso, end_iso, limit=limit)

    def dream_pass(self, short_decay_days: int = 14,
                   edge_decay_factor: float = 0.9,
                   strong_edge_decay_factor: float = 0.95,
                   emotion_nudge: float = 0.05,
                   auto_discover: bool = True,
                   split: bool = False, llm=None,
                   verify: bool = False, verify_days: int = 7) -> dict:
        """Run memory consolidation — like sleep for the brain.

        - Decay short-tier memories older than N days
        - Prune weak synaptic connections
        - Slowly decay strong manual connections
        - Auto-discover semantically close but unconnected memories
        - Equilibrate emotion scores across connected memories

        The dream pass never rewrites what a memory says. Forgetting (short-tier
        decay) archives each row to deleted_memories.jsonl first.

        split: OFF by default (v1.18). Until v1.17 every pass also asked an LLM to
            split "bundled" memories and deleted the originals — see
            split_bundled() for what that cost. Pass split=True to opt in to the
            non-destructive version.
        llm: optional anchor_llm LLM used only when split=True.

        Returns:
            Dict with counts of actions taken.
        """
        results = {}

        # 1. Decay short-tier memories
        results["decayed_memories"] = self.decay_short(days=short_decay_days)
        if results["decayed_memories"]:
            self.reload()

        # 2. Prune weak edges
        results["pruned_edges"] = self.db.decay_edges(
            min_weight=0.1, decay_factor=edge_decay_factor
        )

        # 3. Decay strong manual edges
        results["decayed_strong"] = self.db.decay_strong_edges(
            min_weight=1.5, decay_factor=strong_edge_decay_factor
        )

        # 4. Auto-discover new connections
        if auto_discover:
            import random
            try:
                all_mems = self.db.list_all(limit=20, offset=random.randint(0, max(0, self.count() - 20)))
                auto_connected = 0
                for m in all_mems[:5]:
                    # v1.25: no_cite — a nightly pass must not hand 15 random memories a citation each
                    neighbors = self.search(m["text"][:100], n_results=3, associate=False, hebbian=False,
                                            no_cite=True)
                    for nb in neighbors:
                        if nb["memory_id"] != m["memory_id"]:
                            existing = self.db.get_edge_weight(m["memory_id"], nb["memory_id"])
                            if existing is None:
                                self.db.connect(m["memory_id"], nb["memory_id"], weight=0.3)
                                auto_connected += 1
                results["auto_discovered"] = auto_connected
            except Exception:
                results["auto_discovered"] = 0

        # 5. Equilibrate emotion scores
        results["emotion_equalized"] = self.db.equalize_emotion_scores(
            nudge=emotion_nudge, threshold=0.2
        )

        # 6. Split bundled memories — opt-in only (v1.18)
        results["split_memories"] = 0
        if split:
            try:
                results["split_memories"] = self.split_bundled(batch_size=50, dry_run=False, llm=llm)
            except Exception:
                results["split_memories"] = 0

        # 7. Check recent memories against the raw transcripts — opt-in (v1.20).
        #    Writes a verdict as an annotation + ledger line; never rewrites or deletes.
        if verify:
            try:
                import dream_extras
                results["verify"] = dream_extras.verify_recent(self, llm=llm, days=verify_days)
            except Exception as e:
                results["verify"] = {"skipped": f"{type(e).__name__}: {e}"}

        return results

    def split_bundled(self, batch_size: int = 50, dry_run: bool = False,
                      model: str = "claude-haiku-4-5-20251001", llm=None,
                      max_chars: int = 4000) -> int:
        """Find memories that bundle several unrelated topics and split them.

        OPT-IN (dream_pass(split=True) or a direct call). What v1.18 changed, and why:
        through v1.17 this ran on every dream pass, showed the model only the first
        400 characters of each memory, stored the pieces with TODAY's timestamp and
        then deleted the original. On a store that ran it nightly for two months,
        58% of all rows ended up as re-dated fragments: old events surfaced as
        "a few days ago", recency boost and same-day caps treated them as new, and
        everything past character 400 of a split memory was gone. So now:

          - the model sees the WHOLE memory; anything longer than `max_chars` is
            never split (a bundle that big belongs in `context`, not in pieces);
          - each piece inherits the parent's timestamp, tier, source and entity,
            and carries the parent's full original text in its `context`;
          - the parent is archived to deleted_memories.jsonl before it is removed,
            and its edges move to the first piece;
          - a piece that the near-dup gate folds into an existing memory counts as
            stored (the fact survives there); if no piece could be stored the
            parent stays.

        Args:
            batch_size: memories per LLM call.
            dry_run: identify only, change nothing.
            model: legacy Anthropic model name (used only when ANTHROPIC_API_KEY is
                set and `llm` is None).
            llm: an anchor_llm LLM instance (takes precedence).
            max_chars: memories longer than this are left alone.

        Returns:
            Number of memories split (or that would be, when dry_run).
        """
        llm_inst = llm
        if llm_inst is None:
            try:
                from anchor_llm import get_default_llm, AnthropicLLM, ConfigError
            except ImportError:
                return 0
            try:
                if model and os.getenv("ANTHROPIC_API_KEY"):
                    llm_inst = AnthropicLLM(model=model)
                else:
                    llm_inst = get_default_llm()
            except ConfigError:
                return 0

        system = (
            "You review memories for bundling. A memory should be about ONE topic.\n"
            "If a memory lists multiple unrelated things (e.g. 'built X, wrote Y, fixed Z'),\n"
            "output a JSON array of split items. Each: {\"id\": \"...\", \"into\": [{\"text\": \"...\", \"tag\": \"...\"}]}\n"
            "Each piece must keep the ORIGINAL wording and language of the part it covers — copy, do not\n"
            "paraphrase, summarise or translate — and must keep every date that appears in that part.\n"
            "Same event on different days = different memories.\n"
            "If a memory is fine as-is, skip it (don't include in output). When unsure, do not split.\n"
            "Output [] if nothing to split. Valid JSON only, no markdown fences."
        )

        import json, uuid
        total_split = 0
        offset = 0

        while True:
            batch = self.db.list_all(limit=batch_size, offset=offset)
            if not batch:
                break
            offset += batch_size

            rows = {}
            mem_lines = []
            for m in batch:
                row = self.db.get(m["memory_id"]) or {}
                text = row.get("text") or ""
                if not text or len(text) > max_chars or row.get("pinned"):
                    continue
                rows[m["memory_id"]] = row
                mem_lines.append(f"[{m['memory_id']}] tag={row.get('tag','')} time={row.get('timestamp','')}\n{text}")
            if not mem_lines:
                continue

            try:
                response = llm_inst.call(
                    system=system,
                    user="\n---\n".join(mem_lines),
                    max_tokens=4096,
                    cache_ttl="1h",
                )
                raw = response.text.strip()
                if raw.startswith("```"):
                    raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()
                actions = json.loads(raw)
            except Exception:
                continue

            for item in actions if isinstance(actions, list) else []:
                mid = item.get("id", "")
                into = [x for x in (item.get("into") or []) if (x.get("text") or "").strip()]
                parent = rows.get(mid)
                if not parent or len(into) < 2:
                    continue
                if dry_run:
                    total_split += 1
                    continue
                try:
                    meta = (self._collection.get(ids=[mid], include=["metadatas"]).get("metadatas") or [{}])[0] or {}
                except Exception:
                    meta = {}
                original = parent.get("text") or ""
                if parent.get("context"):
                    original += "\n\n[context]\n" + parent["context"]
                landed = []
                for sub in into:
                    sub_id = f"split_{uuid.uuid4().hex[:8]}"
                    try:
                        got = self.store(
                            sub_id, sub["text"], tag=sub.get("tag") or parent.get("tag") or "general",
                            tier=parent.get("tier") or "long",
                            emotion_score=parent.get("emotion_score") if parent.get("emotion_score") is not None else 0.5,
                            source=meta.get("source"), entity=meta.get("entity") or parent.get("entity"),
                            context=f"[split from {mid}, original text follows]\n{original}",
                            timestamp=parent.get("timestamp"),
                        )
                        landed.append(got)
                    except Exception as e:
                        print(f"[AnchorMemory] split piece failed for {mid}: {e}", file=sys.stderr)
                if not landed:
                    continue  # nothing stored → the parent stays
                try:
                    self.db.migrate_edges(mid, landed[0])
                except Exception:
                    pass
                if self.delete(mid, reason=f"split into {','.join(landed)}"):
                    total_split += 1

        if total_split and not dry_run:
            self.reload()
        return total_split
