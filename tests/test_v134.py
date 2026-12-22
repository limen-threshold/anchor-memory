"""v1.34 — keyword lane by rarity + shared boosts, CJK skips the FTS pre-filter, search_multi lane
quota, heartbeat wrap-up / partial results / hold, journal refusals and archive, draft-version button.
No model download: a hashing embedder stands in for the sentence-transformer."""
import json
import os
import sys
import tempfile
import unittest
from datetime import datetime

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import anchor_memory  # noqa: E402
from anchor_db import AnchorDB  # noqa: E402
import anchor_agent as ag  # noqa: E402
import anchor_journal as aj  # noqa: E402
import anchor_presence as ap  # noqa: E402


class HashEmbedder:
    def __init__(self, *a, **k):
        pass

    def encode(self, text, *a, **k):
        v = np.zeros(64)
        for i, ch in enumerate(text or ""):
            v[(ord(ch) * 31 + i) % 64] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v + 1.0 / 8


def _mem(d):
    anchor_memory.SentenceTransformer = HashEmbedder
    m = anchor_memory.AnchorMemory(d)
    m.near_dup_merge_sim = 0      # the toy embedder would merge everything
    return m


class FtsSkipsCjk(unittest.TestCase):
    def test_cjk_keyword_uses_full_like_scan(self):
        with tempfile.TemporaryDirectory() as d:
            db = AnchorDB(os.path.join(d, "m.db"))
            db.insert("a", "rabbit ear headband for the goose")
            db.insert("b", "给鹅戴了兔耳头像框")
            with db._conn() as conn:
                self.assertEqual(db._fts_candidates(conn, ["头像"], 100), [])          # CJK → no pre-filter
                self.assertEqual(db._fts_candidates(conn, ["rabbit"], 100), ["a"])     # Latin keeps it
            self.assertIn("b", [r["memory_id"] for r in db.keyword_search("头像")])

    def test_keyword_df_counts_each_group_once(self):
        with tempfile.TemporaryDirectory() as d:
            db = AnchorDB(os.path.join(d, "m.db"))
            for i, t in enumerate(["她整理桌面", "她做饭", "她在桌面上放了图", "风车"]):
                db.insert(str(i), t)
            n, dfs = db.keyword_df([["整理"], ["桌面"], ["她"]])
            self.assertEqual((n, dfs), (4, [1, 2, 3]))


class KeywordLane(unittest.TestCase):
    def test_rare_words_outweigh_common_ones_and_common_words_drop(self):
        with tempfile.TemporaryDirectory() as d:
            m = _mem(d)
            for i in range(20):
                m.store(f"c{i}", f"她让制作人看第{i}张图", timestamp="2026-12-01T10:00:00")
            m.store("hit", "她让制作人整理桌面，旧图挪进归档", timestamp="2026-12-09T10:00:00")
            m.store("half", "她让制作人整理一下排期", timestamp="2026-12-10T10:00:00")
            kw = m._keyword_fallback("她让制作人整理桌面", n_results=5)
            ids = [r["memory_id"] for r in kw]
            self.assertEqual(ids[0], "hit")
            self.assertNotIn("c0", ids)                     # only common words in common → not a match
            by = {r["memory_id"]: r["score"] for r in kw}
            self.assertLess(by["hit"], by.get("half", 9))

    def test_keyword_rows_get_the_same_boosts(self):
        with tempfile.TemporaryDirectory() as d:
            m = _mem(d)
            m.store("x", "颠锅教学的手指提示", timestamp="2026-12-20T10:00:00")
            m.store("y", "颠锅教学放一放", timestamp="2026-12-20T11:00:00")
            for _ in range(10):
                m.db.cite("x")
            kw = {r["memory_id"]: r for r in m._keyword_fallback("颠锅教学", n_results=5)}
            self.assertAlmostEqual(kw["x"]["_debug_citation_boost"], m.citation_boost_cap)
            self.assertLess(kw["x"]["score"], kw["y"]["score"])

    def test_search_multi_keeps_the_lane_for_its_recap_and_strips_it_after(self):
        with tempfile.TemporaryDirectory() as d:
            m = _mem(d)
            for i in range(4):
                m.store(f"k{i}", f"风车红黄第{i}版", timestamp="2026-12-20T1%d:00:00" % i)
            seen = []
            real = m.search

            def spy(*a, **k):
                out = real(*a, **k)
                seen.extend(r.get("_debug_source") for r in out)
                return out
            m.search = spy
            res = m.search_multi(["风车红黄", "风车"], n_results_per_query=4, hebbian=False, no_cite=True)
            self.assertIn("keyword", seen)
            self.assertTrue(all("_debug_source" not in r for r in res))


def _resp(text="", calls=None):
    msg = {"content": text}
    if calls:
        msg["tool_calls"] = calls
    return {"choices": [{"message": msg}]}


def _call(name, i=0):
    return [{"id": f"c{i}", "function": {"name": name, "arguments": "{}"}}]


class AgentTurn(unittest.TestCase):
    def test_wrap_up_when_steps_run_out(self):
        sent = []

        def tr(p):
            sent.append(p)
            if p.get("tool_choice") == "none":
                return _resp("Read three pages; the rest tomorrow.")
            return _resp("", _call("read_newspaper", len(sent)))
        res = ag.run_turn(ag.Upstream(transport=tr, model="f"), "", "u", [{"name": "read_newspaper"}],
                          lambda n, a: "page", max_turns=3)
        self.assertEqual(res["stopped"], "max_turns")
        self.assertTrue(res["wrapped_up"])
        self.assertIn("rest tomorrow", res["text"])
        self.assertEqual(len(sent), 4)
        self.assertIn("steps for this turn are used up", sent[-1]["messages"][-1]["content"])

    def test_error_after_tools_returns_what_happened(self):
        n = {"i": 0}

        def tr(p):
            n["i"] += 1
            if n["i"] == 1:
                return _resp("Sent her a note.", _call("send_telegram"))
            raise ag.UpstreamError("upstream 500")
        res = ag.run_turn(ag.Upstream(transport=tr, model="f"), "", "u", [{"name": "send_telegram"}], lambda n_, a: "ok")
        self.assertEqual(res["stopped"], "error")
        self.assertIn("500", res["error"])
        self.assertEqual([t["tool"] for t in res["trace"]], ["send_telegram"])
        self.assertIn("Sent her a note", res["text"])

    def test_error_on_first_request_still_raises(self):
        def tr(p):
            raise ag.UpstreamError("down")
        with self.assertRaises(ag.UpstreamError):
            ag.run_turn(ag.Upstream(transport=tr, model="f"), "", "u", [], lambda n, a: "x")


class PresenceAndJournal(unittest.TestCase):
    def test_refused_journal_write_does_not_count(self):
        with tempfile.TemporaryDirectory() as d:
            calls = {"i": 0}

            def tr(p):
                calls["i"] += 1
                if calls["i"] == 1:
                    sign = ap.SIGN_MARKS[0]
                    return _resp("", [{"id": "j", "function": {"name": "write_journal",
                                                               "arguments": json.dumps({"content": f"{sign} today"})}}])
                return _resp("A quiet day; the bread rose.")
            p = ap.Presence(d, os.path.join(d, "pinned"), ag.Upstream(transport=tr, model="f"), [], lambda n, a: {})
            res = p.beat("journal", datetime(2026, 12, 22, 23, 30))
            self.assertTrue(res["file"])
            with open(res["file"], encoding="utf-8") as f:
                self.assertIn("bread rose", f.read())

    def test_failed_beat_holds_the_scheduler(self):
        with tempfile.TemporaryDirectory() as d:
            def tr(p):
                raise ag.UpstreamError("down")
            p = ap.Presence(d, os.path.join(d, "pinned"), ag.Upstream(transport=tr, model="f"), [], lambda n, a: {})
            now = datetime.now()
            with self.assertRaises(ag.UpstreamError):
                ap._guarded(p, "heartbeat", now)
            self.assertTrue(ap.beat_held(ap.load_state(d), now))

    def test_partial_beat_marks_alarm_fired_and_keeps_text(self):
        with tempfile.TemporaryDirectory() as d:
            n = {"i": 0}

            def tr(p):
                n["i"] += 1
                if n["i"] == 1:
                    return _resp("Checked the window.", _call("read_newspaper"))
                raise ag.UpstreamError("upstream 502")
            p = ap.Presence(d, os.path.join(d, "pinned"), ag.Upstream(transport=tr, model="f"), [], lambda n_, a: {})
            res = p.beat("heartbeat", datetime(2026, 12, 22, 9, 0))
            self.assertEqual(res["stopped"], "error")
            self.assertTrue(res["file"])
            self.assertTrue(ap.load_state(d).get("last_heartbeat_at"))

    def test_journal_overwrite_archives_the_old_page(self):
        with tempfile.TemporaryDirectory() as d:
            aj.write(d, "first version", "2026-12-22")
            self.assertTrue(aj.written({"result": aj.write(d, "second version", "2026-12-22", mode="overwrite")}))
            arch = os.path.join(aj.journal_dir(d), "_archive")
            files = os.listdir(arch)
            self.assertEqual(len(files), 1)
            with open(os.path.join(arch, files[0]), encoding="utf-8") as f:
                self.assertIn("first version", f.read())
            self.assertEqual([x["date"] for x in aj.list_days(d)], ["2026-12-22"])
            self.assertFalse(aj.written({"result": "Nothing written: content was empty."}))


class ReviewFixes(unittest.TestCase):
    """Findings from the two pre-release reviews (Opus 5.5 sub-agent, gpt-6-astra), 2026-12-22."""

    def test_missing_words_do_not_let_a_name_pass_as_full_match(self):
        with tempfile.TemporaryDirectory() as d:
            m = _mem(d)
            for i in range(30):
                m.store(f"m{i}", f"Mira mentioned item {i}", timestamp="2026-12-01T10:00:00")
            for i in range(30):
                m.store(f"x{i}", f"unrelated note {i}", timestamp="2026-12-02T10:00:00")
            self.assertEqual(m._keyword_fallback("Mira dentist invoice", n_results=5), [])

    def test_like_wildcards_are_literal(self):
        with tempfile.TemporaryDirectory() as d:
            db = AnchorDB(os.path.join(d, "m.db"))
            db.insert("a", "rotate the api_key today")
            for i in range(5):
                db.insert(f"b{i}", f"the api-key and apiXkey {i}")
            self.assertEqual(db.keyword_df([["api_key"]]), (6, [1]))
            self.assertEqual(db.keyword_df([["50%"]])[1], [0])
            self.assertEqual(db.keyword_df([[]])[1], [0])                 # empty group: no SQL error

    def test_df_cache_follows_store_changes(self):
        with tempfile.TemporaryDirectory() as d:
            db = AnchorDB(os.path.join(d, "m.db"))
            db.insert("a", "风车红黄")
            self.assertEqual(db.keyword_df([["风车"]]), (1, [1]))
            db.insert("b", "风车又改了")
            self.assertEqual(db.keyword_df([["风车"]]), (2, [2]))

    def test_malformed_reply_after_a_tool_keeps_the_partial_result(self):
        n = {"i": 0}

        def tr(p):
            n["i"] += 1
            if n["i"] == 1:
                return _resp("Sent it.", _call("send_telegram"))
            return {"choices": [{"message": None}]}
        res = ag.run_turn(ag.Upstream(transport=tr, model="f"), "", "u", [{"name": "send_telegram"}], lambda a, b: "ok")
        self.assertEqual(res["stopped"], "error")
        self.assertEqual([t["tool"] for t in res["trace"]], ["send_telegram"])

    def test_old_style_upstream_without_tool_choice_still_wraps_up(self):
        class OldUpstream:
            def __init__(self):
                self.n = 0

            def ready(self):
                return True

            def chat(self, messages, tools=None, temperature=None):
                self.n += 1
                if tools:
                    return _resp("", _call("read_newspaper", self.n))
                return _resp("Wrote it down.")
        res = ag.run_turn(OldUpstream(), "", "u", [{"name": "read_newspaper"}], lambda a, b: "x", max_turns=2)
        self.assertTrue(res["wrapped_up"])
        self.assertIn("Wrote it down", res["text"])

    def test_room_turns_do_not_get_the_wrap_up_note(self):
        with tempfile.TemporaryDirectory() as d:
            sent = []

            def tr(p):
                sent.append(p)
                return _resp("", _call("read_newspaper", len(sent)))
            p = ap.Presence(d, os.path.join(d, "pinned"), ag.Upstream(transport=tr, model="f"), [], lambda a, b: {}, max_turns=2)
            p.beat("room", datetime(2026, 12, 22, 15, 0))
            self.assertTrue(all(x.get("tool_choice") != "none" for x in sent))

    def test_failed_slot_stays_due_after_the_hold(self):
        st = {"fired_retry": {"2026-12-22 09:00": True}}
        late = datetime(2026, 12, 22, 9, 40)                                # past the 20-minute window
        self.assertEqual(ap.slots_due(late, [(9, 0)], st), ["2026-12-22 09:00"])
        st["fired"] = {"2026-12-22 09:00": True}
        self.assertEqual(ap.slots_due(late, [(9, 0)], st), [])
        self.assertEqual(ap.slots_due(datetime(2026, 12, 23, 9, 40), [(9, 0)], {"fired_retry": {"2026-12-22 09:00": True}}), [])

    def test_two_overwrites_in_one_second_keep_both_archives(self):
        with tempfile.TemporaryDirectory() as d:
            aj.write(d, "v1", "2026-12-22")
            aj.write(d, "v2", "2026-12-22", mode="overwrite")
            aj.write(d, "v3", "2026-12-22", mode="overwrite")
            arch = os.path.join(aj.journal_dir(d), "_archive")
            bodies = sorted(open(os.path.join(arch, f), encoding="utf-8").read() for f in os.listdir(arch))
            self.assertEqual(len(bodies), 2)
            self.assertIn("v1", bodies[0]); self.assertIn("v2", bodies[1])


if __name__ == "__main__":
    unittest.main()
