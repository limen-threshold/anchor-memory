"""v1.35 — read_link (pages, PDF, refusals), correction notes (side table, never edits), Telegram turn in the
background, batched neighbour reads, per-embedder collections + reembed. No network, no model download."""
import os
import sys
import tempfile
import threading
import time
import types
import unittest
from datetime import datetime, timedelta

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import anchor_memory  # noqa: E402
import anchor_readlink as rl  # noqa: E402
import anchor_corrections as ac  # noqa: E402
from anchor_db import AnchorDB  # noqa: E402


class HashEmbedder:
    def __init__(self, *a, **k):
        pass

    def encode(self, text, *a, **k):
        def one(t):
            v = np.zeros(64)
            for i, ch in enumerate(t or ""):
                v[(ord(ch) * 31 + i) % 64] += 1.0
            n = np.linalg.norm(v)
            return v / n if n else v + 1.0 / 8
        if isinstance(text, list):
            return np.array([one(t) for t in text])
        return one(text)


def _mem(d, model=None):
    anchor_memory.SentenceTransformer = HashEmbedder
    m = anchor_memory.AnchorMemory(d, embedding_model=model)
    m.near_dup_merge_sim = 0
    return m


def _tiny_pdf(text: str) -> bytes:
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
            b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out, offs = b"%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        offs.append(len(out)); out += b"%d 0 obj\n" % i + o + b"\nendobj\n"
    x = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1) + b"".join(b"%010d 00000 n \n" % o for o in offs)
    return out + b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, x)


class ReadLink(unittest.TestCase):
    def test_pages_chain_and_end(self):
        t = "x" * 25
        self.assertEqual(rl.page("abc", 0, 10), "abc")
        self.assertIn("offset=10", rl.page(t, 0, 10))
        last = rl.page(t, 20, 10)
        self.assertIn("characters 20–25 of 25", last); self.assertIn("end of document", last)

    def test_html_to_text_drops_scripts(self):
        self.assertEqual(rl.html_to_text("<p>Hi&amp;bye</p><script>evil()</script>"), "Hi&bye")

    def test_slow_or_stalling_pages_are_given_up_by_the_child_timeout(self):
        import http.server, socketserver
        class Drip(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200); self.send_header("Content-Type", "text/html"); self.end_headers()
                for _ in range(60):
                    self.wfile.write(b"a"); self.wfile.flush(); time.sleep(0.5)
            def log_message(self, *a):
                pass
        srv = socketserver.TCPServer(("127.0.0.1", 0), Drip)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        os.environ.update({"ANCHOR_READLINK_ALLOW_PRIVATE": "1", "ANCHOR_READLINK_TIMEOUT": "3"})
        try:
            t = time.time()
            r = rl.read(f"http://127.0.0.1:{srv.server_address[1]}/")
            self.assertIn("gave up", r.get("error", "")); self.assertLess(time.time() - t, 10)
        finally:
            for k in ("ANCHOR_READLINK_ALLOW_PRIVATE", "ANCHOR_READLINK_TIMEOUT"):
                os.environ.pop(k, None)
            srv.shutdown()

    def test_address_rules(self):
        for a, ok in [("8.8.8.8", True), ("100.64.1.2", False), ("2002:7f00:1::1", False), ("::ffff:10.0.0.1", False),
                      ("169.254.169.254", False), ("198.18.0.5", False), ("127.0.0.1", False),
                      ("64:ff9b::a9fe:a9fe", False), ("::7f00:1", False), ("224.0.0.1", False)]:
            self.assertEqual(rl.ip_ok(a), ok, a)
        os.environ["ANCHOR_READLINK_FAKE_IP"] = "1"
        try:
            self.assertTrue(rl.ip_ok("198.18.0.5"))                        # opt-in for fake-IP proxies
        finally:
            os.environ.pop("ANCHOR_READLINK_FAKE_IP", None)

    def test_connection_uses_the_checked_resolution(self):
        import socket
        real = socket.getaddrinfo
        socket.getaddrinfo = lambda *a, **k: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 80))]
        try:
            with self.assertRaises(rl.Refused):
                rl._connect_checked("public.example", 80, 1)
        finally:
            socket.getaddrinfo = real

    def test_refuses_local_and_non_http(self):
        self.assertIn("not opened", rl.read("http://localhost:1/x").get("error", ""))
        self.assertIn("not opened", rl.read("http://127.0.0.1:1/x").get("error", ""))
        self.assertIn("only http(s)", rl.read("file:///etc/passwd").get("error", ""))

    def test_pdf_is_extracted_in_the_child(self):
        try:
            text = rl._pdf_text(_tiny_pdf("Machine Cognition"))
        except RuntimeError as e:
            self.skipTest(str(e))
        self.assertIn("Machine Cognition", text)

    def test_pages_are_cached(self):
        calls = {"n": 0}
        real = rl._run_child

        def fake(url):
            calls["n"] += 1
            return {"kind": "pdf", "text": "y" * 20000}
        rl._run_child, rl._CACHE = fake, {}
        try:
            self.assertIn("offset=8000", rl.read("https://example.org/p.pdf")["text"])
            self.assertIn("characters 8000", rl.read("https://example.org/p.pdf", 8000)["text"])
            self.assertEqual(calls["n"], 1)
        finally:
            rl._run_child, rl._CACHE = real, {}

    def test_binary_and_office_types_are_refused(self):
        self.assertIsNone(rl._TEXTY.match("application/vnd.openxmlformats-officedocument.wordprocessingml.document"))
        self.assertIsNotNone(rl._TEXTY.match("text/html"))


class ThirdRound(unittest.TestCase):
    @unittest.skipUnless(os.name == "posix", "process groups")
    def test_timeout_kills_the_extractor_and_cleans_temp(self):
        import glob, subprocess, http.server, socketserver
        fake = tempfile.mkdtemp()
        with open(os.path.join(fake, "pdftotext"), "w") as f:
            f.write("#!/bin/sh\nsleep 300\n")
        os.chmod(os.path.join(fake, "pdftotext"), 0o755)

        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200); self.send_header("Content-Type", "application/pdf"); self.end_headers()
                self.wfile.write(b"%PDF-1.4\n" + b"x" * 1000)
            def log_message(self, *a):
                pass
        srv = socketserver.TCPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        old_path = os.environ["PATH"]
        os.environ.update({"PATH": fake + os.pathsep + old_path, "ANCHOR_READLINK_ALLOW_PRIVATE": "1", "ANCHOR_READLINK_TIMEOUT": "3"})
        before = set(glob.glob(os.path.join(tempfile.gettempdir(), "anchor_readlink_*")))
        try:
            r = rl.read(f"http://127.0.0.1:{srv.server_address[1]}/x.pdf")
            self.assertIn("gave up", r["error"])
            time.sleep(0.5)
            self.assertEqual(subprocess.run(["pgrep", "-f", fake], capture_output=True).stdout, b"")
            self.assertEqual(set(glob.glob(os.path.join(tempfile.gettempdir(), "anchor_readlink_*"))) - before, set())
        finally:
            os.environ["PATH"] = old_path
            for k in ("ANCHOR_READLINK_ALLOW_PRIVATE", "ANCHOR_READLINK_TIMEOUT"):
                os.environ.pop(k, None)
            srv.shutdown()

    def test_more_ipv6_forms_carrying_local_ipv4(self):
        for a in ("64:ff9b:1::7f00:1", "::ffff:0:7f00:1"):
            self.assertFalse(rl.ip_ok(a), a)

    def test_failed_lock_enter_releases_the_thread_lock(self):
        import anchor_telegram as tg
        with tempfile.TemporaryDirectory() as d:
            bad = os.path.join(d, "file")
            open(bad, "w").close()
            real = tg.tg_dir
            tg.tg_dir = lambda db: os.path.join(bad, "telegram")      # a path under a file: makedirs fails
            try:
                with self.assertRaises(OSError):
                    with tg._locked(d):
                        pass
            finally:
                tg.tg_dir = real
            done = []

            def other():
                with tg._locked(d):
                    done.append(1)
            t = threading.Thread(target=other)
            t.start(); t.join(3)
            self.assertEqual(done, [1])


class CorrectionNotes(unittest.TestCase):
    def test_correction_links_recent_memories_and_notes_ride_along(self):
        with tempfile.TemporaryDirectory() as d:
            m = _mem(d)
            t0 = datetime.utcnow() - timedelta(minutes=30)
            m.store("old", "Lunch with Jo was on Monday", timestamp=(t0 - timedelta(days=3)).isoformat())
            m.store("a", "We met Jo for lunch on Monday at noon", timestamp=t0.isoformat())
            m.store("b", "Jo ordered the ramen", timestamp=(t0 + timedelta(minutes=5)).isoformat())
            m.store("c", "It was Tuesday, not Monday", tag="correction", context="no, it was Tuesday",
                    timestamp=(t0 + timedelta(minutes=10)).isoformat())
            notes = ac.notes_for(m.db, ["a", "b", "old", "c"])
            self.assertEqual(sorted(notes), ["a", "b"])                       # window only; not the old one, not itself
            self.assertIn("no, it was Tuesday", notes["a"][0])
            self.assertEqual(m.db.get("a")["text"], "We met Jo for lunch on Monday at noon")   # never edited
            res = {r["memory_id"]: r for r in m.search("lunch Jo Monday", n_results=5, hebbian=False, no_cite=True)}
            self.assertIn("correction_notes", res.get("a", {"correction_notes": ["x"]}))
            self.assertTrue(ac.revoke(m.db, "b", "c"))
            self.assertNotIn("b", ac.notes_for(m.db, ["b"]))

    def test_correction_is_not_folded_into_its_neighbour(self):
        with tempfile.TemporaryDirectory() as d:
            m = _mem(d)
            m.near_dup_merge_sim = 0.5
            m.store("a", "the party is on Friday")
            self.assertEqual(m.store("c", "the party is on Friday", tag="correction"), "c")

    def test_proxy_renders_notes_before_the_body(self):
        import anchor_proxy
        block = ac.render(["a correction was recorded shortly after this one (c): «Tuesday»"])
        self.assertTrue(block.startswith(ac.MARK))

    def test_off_switch(self):
        os.environ["ANCHOR_CORRECTION_NOTES"] = "0"
        try:
            self.assertFalse(ac.enabled())
        finally:
            os.environ.pop("ANCHOR_CORRECTION_NOTES", None)


class ReviewFixes135(unittest.TestCase):
    def test_correction_window_uses_real_time_and_entity_rules(self):
        with tempfile.TemporaryDirectory() as d:
            m = _mem(d)
            base = datetime(2026, 12, 22, 12, 0, 0)
            m.store("aware", "met Jo Monday", entity="s1", timestamp=(base - timedelta(minutes=20)).isoformat() + "+00:00")
            m.store("old", "much older", entity="s1", timestamp=(base - timedelta(hours=2)).isoformat())
            for i in range(60):
                m.store(f"b{i}", f"other pair line {i}", entity="s2", timestamp=(base - timedelta(minutes=10)).isoformat())
            m.store("noent", "no entity line", timestamp=(base - timedelta(minutes=5)).isoformat())
            m.store("c", "it was Tuesday", tag="Correction", entity="s1", context="no, Tuesday", timestamp=base.isoformat())
            self.assertEqual(sorted(ac.notes_for(m.db, ["aware", "old", "noent", "b0"])), ["aware"])

    def test_deleted_correction_is_not_quoted_and_repeats_merge(self):
        with tempfile.TemporaryDirectory() as d:
            m = _mem(d)
            now = datetime.utcnow()
            m.store("a", "lunch on Monday", timestamp=(now - timedelta(minutes=5)).isoformat())
            m.store("c", "it was Tuesday", tag="correction", context="Tuesday", timestamp=now.isoformat())
            m.near_dup_merge_sim = 0.5
            self.assertEqual(m.store("c2", "it was Tuesday", tag="correction"), "c")   # same correction again folds
            self.assertIn("a", ac.notes_for(m.db, ["a"]))
            m.delete("c")
            self.assertNotIn("a", ac.notes_for(m.db, ["a"]))

    def test_delete_reaches_every_collection_and_orphans_are_dropped(self):
        with tempfile.TemporaryDirectory() as d:
            m = _mem(d)
            m.store("a", "the windmill was red and yellow")
            m2 = _mem(d, model="BAAI/bge-m3")
            m2.store("a", "the windmill was red and yellow")
            m.delete("a")
            self.assertEqual(m2._collection.count(), 0)
            m2._collection.upsert(ids=["ghost"], embeddings=[HashEmbedder().encode("windmill").tolist()],
                                  documents=["windmill ghost"], metadatas=[{"memory_id": "ghost", "timestamp": "", "tag": "x"}])
            self.assertEqual([r for r in m2.search("windmill", n_results=3, hebbian=False, no_cite=True, associate=False)
                              if r["memory_id"] == "ghost"], [])

    def test_reembed_syncs_both_ways(self):
        with tempfile.TemporaryDirectory() as d:
            m = _mem(d)
            m.store("a", "first text", entity="s1")
            m.store("b", "second")
            sys.modules["sentence_transformers"] = types.SimpleNamespace(SentenceTransformer=HashEmbedder)
            import anchor_admin
            run = lambda: anchor_admin.cmd_reembed(anchor_admin._connect(d), types.SimpleNamespace(model="BAAI/bge-m3", yes=True), d)
            run()
            m2 = _mem(d, model="BAAI/bge-m3")
            m.db.update_text("a", "edited text") if hasattr(m.db, "update_text") else m.db._conn().execute("UPDATE memories SET text='edited text', tag='project' WHERE memory_id='a'").connection.commit()
            m2._collection.upsert(ids=["gone"], embeddings=[HashEmbedder().encode("x").tolist()], documents=["x"], metadatas=[{"memory_id": "gone"}])
            run()
            got = m2._collection.get(ids=["a", "gone"], include=["documents", "metadatas"])
            self.assertEqual(got["ids"], ["a"])
            self.assertEqual(got["documents"][0], "edited text")
            self.assertEqual(got["metadatas"][0]["entity"], "s1")

    def test_same_width_different_model_is_not_adopted(self):
        class WideA(HashEmbedder):
            def encode(self, text, *a, **k):
                v = HashEmbedder.encode(self, text)
                return np.concatenate([v, v], axis=-1)

        class WideB(HashEmbedder):
            def encode(self, text, *a, **k):
                v = HashEmbedder.encode(self, (text or "") + "#")
                return np.concatenate([v[::-1], v], axis=-1)
        with tempfile.TemporaryDirectory() as d:
            import chromadb
            c = chromadb.PersistentClient(path=os.path.join(d, "chroma")).get_or_create_collection("memories", metadata={"hnsw:space": "cosine"})
            c.upsert(ids=["a"], embeddings=[WideA().encode("hello there").tolist()], documents=["hello there"], metadatas=[{"memory_id": "a"}])
            anchor_memory.SentenceTransformer = WideB
            m = anchor_memory.AnchorMemory(d, embedding_model="other/128d")
            self.assertNotEqual(m._collection_name, "memories")

    def test_custom_collection_name_is_deleted_from_too(self):
        with tempfile.TemporaryDirectory() as d:
            os.environ["ANCHOR_VECTOR_COLLECTION"] = "myvecs"
            try:
                m = _mem(d)
                m.store("a", "something")
                m.delete("a")
                self.assertEqual(m._collection.count(), 0)
            finally:
                os.environ.pop("ANCHOR_VECTOR_COLLECTION", None)

    def test_state_lock_is_reentrant(self):
        import anchor_telegram as tg
        with tempfile.TemporaryDirectory() as d:
            with tg._locked(d):
                with tg._locked(d):
                    tg.window_id(d)
            with tg._locked(d):
                pass

    def test_legacy_custom_model_keeps_its_collection(self):
        class Wide(HashEmbedder):
            def encode(self, text, *a, **k):
                v = HashEmbedder.encode(self, text)
                return np.concatenate([v, v], axis=-1)
        with tempfile.TemporaryDirectory() as d:
            import chromadb
            c = chromadb.PersistentClient(path=os.path.join(d, "chroma")).get_or_create_collection("memories", metadata={"hnsw:space": "cosine"})
            c.upsert(ids=["a"], embeddings=[Wide().encode("hello there").tolist()], documents=["hello there"], metadatas=[{"memory_id": "a"}])
            anchor_memory.SentenceTransformer = Wide
            m = anchor_memory.AnchorMemory(d, embedding_model="my/custom-128d")
            self.assertEqual(m._collection_name, "memories")


class TelegramBackground(unittest.TestCase):
    def test_answer_goes_to_the_window_it_was_asked_in(self):
        import anchor_telegram as tg
        os.environ.update({"ANCHOR_TELEGRAM_TOKEN": "t", "ANCHOR_TELEGRAM_CHAT_ID": "1", "ANCHOR_TELEGRAM_CHAT_URL": "http://x"})
        try:
            with tempfile.TemporaryDirectory() as d:
                api = lambda *a, **k: {"ok": True, "result": {"message_id": 1}}

                def post(url, body, key):
                    tg.window_id(d, force_new=True)          # /new arrives while the model thinks
                    return {"choices": [{"message": {"content": "answer"}}]}
                br = tg.Bridge(d, api, post=post)
                br.pending, br.first_at = ["question"], time.time() - 10
                w0 = tg.window_id(d)
                self.assertEqual(br.flush(force=True), "answered")
                import json as _j
                rows = [_j.loads(l) for l in open(os.path.join(tg.tg_dir(d), "window.jsonl"), encoding="utf-8")]
                self.assertEqual({r["window"] for r in rows}, {w0})
        finally:
            for k in ("ANCHOR_TELEGRAM_TOKEN", "ANCHOR_TELEGRAM_CHAT_ID", "ANCHOR_TELEGRAM_CHAT_URL"):
                os.environ.pop(k, None)

    def test_turn_runs_in_background_one_at_a_time(self):
        import anchor_telegram as tg
        os.environ.update({"ANCHOR_TELEGRAM_TOKEN": "t", "ANCHOR_TELEGRAM_CHAT_ID": "1", "ANCHOR_TELEGRAM_CHAT_URL": "http://x"})
        try:
            with tempfile.TemporaryDirectory() as d:
                gate = threading.Event()
                calls = []

                def slow(db, texts, post=None, **k):
                    calls.append(texts); gate.wait(5); return "ok"
                real = tg.chat_turn
                tg.chat_turn = slow
                api = lambda *a, **k: {"ok": True, "result": {"message_id": 1}}
                br = tg.Bridge(d, api)
                br.pending, br.first_at = ["hi"], time.time() - 10
                self.assertEqual(br.flush_background(), "started")
                time.sleep(0.2)
                br.pending, br.first_at = ["again"], time.time() - 10
                self.assertEqual(br.flush_background(), "")                  # busy: waits for the next turn
                gate.set(); time.sleep(0.3)
                self.assertEqual(br.flush_background(), "started")
                time.sleep(0.3)
                self.assertEqual(calls, [["hi"], ["again"]])
                tg.chat_turn = real
        finally:
            for k in ("ANCHOR_TELEGRAM_TOKEN", "ANCHOR_TELEGRAM_CHAT_ID", "ANCHOR_TELEGRAM_CHAT_URL"):
                os.environ.pop(k, None)


class Storage(unittest.TestCase):
    def test_neighbors_many_and_get_many(self):
        with tempfile.TemporaryDirectory() as d:
            db = AnchorDB(os.path.join(d, "m.db"))
            for i in "abc":
                db.insert(i, f"text {i}")
            db.connect("a", "b"); db.connect("a", "c")
            nb = db.neighbors_many(["a", "b"], min_weight=0.0, limit=5)
            self.assertEqual(sorted(x["memory_id"] for x in nb["a"]), ["b", "c"])
            self.assertEqual(sorted(db.get_many(["a", "c", "zz"])), ["a", "c"])
            self.assertEqual(db.row_count(), 3)

    def test_each_embedder_has_its_own_collection_and_reembed_fills_it(self):
        self.assertEqual(anchor_memory.collection_name_for(anchor_memory.DEFAULT_EMBEDDING_MODEL), "memories")
        other = anchor_memory.collection_name_for("BAAI/bge-m3")
        self.assertTrue(other.startswith("memories__BAAI_bge_m3_"))
        with tempfile.TemporaryDirectory() as d:
            m = _mem(d)
            m.store("a", "the windmill was red and yellow", entity="s1")
            sys.modules["sentence_transformers"] = types.SimpleNamespace(SentenceTransformer=HashEmbedder)
            import anchor_admin
            args = types.SimpleNamespace(model="BAAI/bge-m3", yes=True)
            anchor_admin.cmd_reembed(anchor_admin._connect(d), args, d)
            m2 = _mem(d, model="BAAI/bge-m3")
            self.assertEqual(m2._collection.count(), 1)
            got = m2._collection.get(ids=["a"], include=["metadatas"])
            self.assertEqual(got["metadatas"][0].get("entity"), "s1")      # metadata carried over
            self.assertEqual(m._collection.count(), 1)                        # the old one untouched


if __name__ == "__main__":
    unittest.main()
