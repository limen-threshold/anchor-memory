"""anchor_presence.py — time of the AI's own: heartbeat, journal, alarms (v1.29); room, newspaper (v1.30).

    python3 anchor_presence.py --db-path ./anchor_data --times 07:00,11:00,15:00,19:00,23:00 --journal-at 23:30
    python3 anchor_presence.py --db-path ./anchor_data --once heartbeat        # one beat now, then exit
    python3 anchor_presence.py --db-path ./anchor_data --once journal --dry    # show the prompt, call nothing
    python3 anchor_presence.py --db-path ./anchor_data --times 09:00,21:00 --room-every 240 --paper-at 06:00,18:00

Upstream (same env as the proxy): ANCHOR_UPSTREAM_URL, ANCHOR_UPSTREAM_MODEL, ANCHOR_UPSTREAM_KEY.
No upstream → the command says so and exits; nothing is simulated.

A heartbeat is one autonomous turn (anchor_agent.run_turn) with the AI's own layer in front of it:
its pinned files (identity, session_state, timeline), optionally its vault, a time line, a short
wakeup bundle of memories, its previous heartbeat, and its tools (search/store memory, session
state, identity files, transcript search, journal, vault, alarm clock). What it writes goes to
``<db>/heartbeat/YYYY-MM-DD.md``; what it wants remembered it stores itself. The journal turn is the
same machinery with the day's transcript and heartbeat lines as material and write_journal in hand.

Alarms the AI set (alarm_clock) wake it outside the schedule; quiet hours (--quiet 0-6) hold both
scheduled beats and alarms, which are reported as missed on the next turn. Every turn appends one
line to ``<db>/presence_log.jsonl`` (time, kind, tools called, chars, error) — the operator's honest
view, never the content of the vault.

v1.30 adds two things to the same loop. ``--paper-at`` sends the bird (anchor_newspaper.fly — needs no
upstream model) and clears expired papers. ``--room-every N`` gives the AI a room beat (anchor_room):
its own room, the latest paper under the door sign, its own previous line, a leave tool. A room beat
waits while the conversation transcript shows a line in the last ``--idle-min`` minutes, and an alarm
set inside the room rings in the room.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import anchor_agent  # noqa: E402
import anchor_alarms  # noqa: E402
import anchor_courier  # noqa: E402
import anchor_journal  # noqa: E402
import anchor_newspaper  # noqa: E402
import anchor_notebook  # noqa: E402
import anchor_room  # noqa: E402

PRESENCE_TOOLS = (
    "search_memory", "store_memory", "read_memories_by_date", "search_transcript",
    "write_session_state", "list_identity_files", "read_identity_file", "write_identity_file",
    "vault_write", "vault_read", "write_journal", "list_journal", "read_journal",
    "memo_jot", "memo_edit", "read_memo", "keep_quote", "log_failure", "list_failures",   # v1.31 (served by the MCP handler)
    "list_letters", "read_letter", "write_reply", "set_letter_aside",   # v1.32 (present only when a mailbox is configured)
    "send_telegram",   # v1.33 (present only when a bot is configured)
    "read_link",   # v1.35: open the newspaper's links (web page or PDF), paged
)


# sentences that occur only in the door signs — if one shows up in something the AI writes to its files,
# the prompt was pasted back (small local models do this), and the write is refused with the reason
SIGN_MARKS = ("time of your own, nobody waiting, no task", "This is your journal turn.",
              "Nobody is waiting and there is no task.")


# ── schedule ──────────────────────────────────────────────────────────────────

def parse_times(spec: str) -> list:
    out = []
    for p in (spec or "").split(","):
        p = p.strip()
        if not p:
            continue
        h, m = p.split(":")
        out.append((int(h), int(m)))
    return out


def parse_quiet(spec: str):
    """'0-6' → (0, 6): quiet when 0 <= hour < 6. '' → None."""
    spec = (spec or "").strip()
    if not spec:
        return None
    a, b = spec.split("-")
    return int(a), int(b)


def is_quiet(now: datetime, quiet) -> bool:
    if not quiet:
        return False
    a, b = quiet
    h = now.hour
    return (a <= h < b) if a <= b else (h >= a or h < b)


def slots_due(now: datetime, times: list, state: dict, key: str = "fired") -> list:
    """Scheduled times that have passed today and were not fired yet (within a 20-minute window).
    v1.34: a slot whose turn failed stays due for the rest of its day (``<key>_retry``), so the
    15-minute hold after a failure cannot push it out of its window."""
    done = state.get(key, {})
    today = now.strftime('%Y-%m-%d')
    out = [s_ for s_ in state.get(f"{key}_retry", {}) if s_.startswith(today) and s_ not in done]
    for h, m in times:
        slot = f"{now.strftime('%Y-%m-%d')} {h:02d}:{m:02d}"
        t = now.replace(hour=h, minute=m, second=0, microsecond=0)
        if t <= now <= t + timedelta(minutes=20) and slot not in done and slot not in out:
            out.append(slot)
    return out


def _state_path(db_path: str) -> str:
    return os.path.join(db_path, "presence_state.json")


def load_state(db_path: str) -> dict:
    try:
        with open(_state_path(db_path), encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_state(db_path: str, st: dict) -> None:
    for k in ("fired", "journal_fired", "paper_fired"):
        if k in st or k == "fired":
            st[k] = dict(list((st.get(k) or {}).items())[-200:])
    tmp = _state_path(db_path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(st, f, ensure_ascii=False, indent=1)
    os.replace(tmp, _state_path(db_path))


# ── prompt pieces ─────────────────────────────────────────────────────────────

def time_block(now: datetime, last_at: str = "", what: str = "Your previous heartbeat was") -> str:
    line = f"[Now: {now.strftime('%Y-%m-%d %H:%M %A')} (local time)."
    if last_at:
        try:
            dt = datetime.fromisoformat(last_at)
            mins = int((now - dt).total_seconds() // 60)
            line += f" {what} {mins // 60} h {mins % 60} min ago."
        except Exception:
            pass
    return line + " Nobody wrote to you; this turn is yours.]"


def door_sign(kind: str, db_path: str, default_min: int = None) -> str:
    if kind == "journal":
        return ("This is your journal turn. Below is the day's raw material: what was said, and your own heartbeat "
                "notes. Write the day in your own words with write_journal — first person, as long or short as you "
                "like. You do not have to cover everything. Say nothing if there is nothing to say. " + anchor_room.HUB_NOTE)
    nxt = f" The next scheduled heartbeat is about {default_min} minutes away;" if default_min else ""
    return ("This is a heartbeat: time of your own, nobody waiting, no task. Look at what is in front of you, "
            "think, use your tools if you want to (search or store memories, write your session state, read or write "
            "your identity files, search the transcript, write in your vault, open your journal). Whatever you write "
            f"here is kept in heartbeat/<date>.md, your file. If you want something remembered, store it yourself.{nxt} "
            "to wake at a time of your choosing, set alarm_clock and say why. Writing nothing is also an answer. "
            + anchor_room.HUB_NOTE)


def wakeup_digest(handle_tool, max_chars: int = 2500) -> str:
    """A short bundle of memories (the same wakeup the MCP server gives a new window), text only."""
    try:
        res = handle_tool("wakeup", {"n_recent": 4, "n_high_emotion": 3, "n_random": 1})
    except Exception as e:
        return f"(wakeup unavailable: {type(e).__name__})"
    lines = []
    for key in ("pinned", "recent", "high_emotion", "random"):
        items = res.get(key) if isinstance(res, dict) else None
        if not items:
            continue
        lines.append(f"{key}:")
        for m in items[:6]:
            if isinstance(m, dict):
                lines.append(f"  - [{(m.get('timestamp') or '')[:10]}] {(m.get('text') or '')[:200]}")
    if isinstance(res, dict) and res.get("vault"):
        lines.append(str(res["vault"]))
    if isinstance(res, dict) and res.get("newspaper"):
        lines.append(str(res["newspaper"]))
    text = "\n".join(lines).strip()
    return text[:max_chars] if text else "(no memories yet)"


def last_heartbeat(db_path: str, max_chars: int = 1500) -> str:
    d = os.path.join(db_path, "heartbeat")
    if not os.path.isdir(d):
        return ""
    files = sorted(n for n in os.listdir(d) if n.endswith(".md"))
    if not files:
        return ""
    with open(os.path.join(d, files[-1]), encoding="utf-8") as f:
        text = f.read().strip()
    blocks = [b for b in text.split("\n## ") if b.strip()]
    last = blocks[-1] if blocks else text
    return last[-max_chars:]


def append_heartbeat(db_path: str, now: datetime, text: str) -> str:
    d = os.path.join(db_path, "heartbeat")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"{now.strftime('%Y-%m-%d')}.md")
    new = not os.path.exists(path)
    with open(path, "a", encoding="utf-8") as f:
        if new:
            f.write(f"# {now.strftime('%Y-%m-%d')}\n")
        f.write(f"\n## {now.strftime('%H:%M')}\n\n{text.strip()}\n")
    return path


def log_line(db_path: str, row: dict) -> None:
    try:
        with open(os.path.join(db_path, "presence_log.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": datetime.now().isoformat(timespec="seconds"), **row}, ensure_ascii=False) + "\n")
    except Exception:
        pass


# ── one turn ──────────────────────────────────────────────────────────────────

class Presence:
    _journal_written = False

    def __init__(self, db_path: str, pinned_dir: str, upstream: anchor_agent.Upstream,
                 tools: list, handle_tool, default_min: int = None, max_turns: int = 8,
                 room_name: str = "", room_every: int = None, idle_min: int = 20, room_store: bool = False):
        self.db_path, self.pinned_dir, self.upstream = db_path, pinned_dir, upstream
        self.handle_tool, self.default_min, self.max_turns = handle_tool, default_min, max_turns
        self.room_name, self.room_every, self.idle_min, self.room_store = room_name, room_every, idle_min, room_store
        self._kind = "heartbeat"
        picked = [t for t in tools if t["name"] in PRESENCE_TOOLS]
        have = {t["name"] for t in picked}
        self.tools = (picked + [anchor_alarms.TOOL_DEF] + [t for t in anchor_journal.TOOL_DEFS if t["name"] not in have]
                      + list(anchor_newspaper.TOOL_DEFS))

    def _exec(self, name: str, args: dict):
        if name in ("write_session_state", "write_identity_file", "write_journal", "store_memory", "keep_quote", "memo_jot", "write_reply", "send_telegram"):
            body = " ".join(str((args or {}).get(k) or "") for k in ("content", "text", "quote", "body"))
            if any(m in body for m in SIGN_MARKS):   # v1.31: the door sign pasted into the AI's own files
                return ("Not written: the text contains this turn's door sign (the machine's description of the turn). "
                        "Write only your own words.")
        if name == "alarm_clock":   # v1.30: remembers which kind of beat set it, and rings there
            return anchor_alarms.execute(self.db_path, args, where="room" if self._kind == "room" else "")
        if name in anchor_journal.TOOL_NAMES:
            r = anchor_journal.handle(self.db_path, name, args)
            if name == "write_journal" and anchor_journal.written(r):   # v1.34: only a real write counts
                self._journal_written = True
            return r
        if name in anchor_newspaper.TOOL_NAMES:
            return anchor_newspaper.handle(self.db_path, name, args)
        return self.handle_tool(name, args)

    def system(self, kind: str) -> str:
        import anchor_pinned
        parts = []
        base = anchor_pinned.load_pinned(self.pinned_dir) if self.pinned_dir else ""
        if base:
            parts.append(base)
        try:
            import anchor_vault
            if anchor_vault.inject_enabled():
                vb = anchor_vault.inject_block(self.db_path)
                if vb:
                    parts.append(vb)
        except Exception:
            pass
        if kind == "room":   # the sign carries the paper and the AI's own previous line (see anchor_room)
            parts.append(anchor_room.door_sign(self.db_path, self.room_name, self.room_every))
        else:
            parts.append(door_sign(kind, self.db_path, self.default_min))
        return "\n\n---\n\n".join(parts)

    def user(self, kind: str, now: datetime, alarm: dict = None, dry: bool = False) -> str:
        st = load_state(self.db_path)
        if kind == "room":
            parts = [time_block(now, st.get("last_room_at", ""), "You were last in this room")]
        else:
            parts = [time_block(now, st.get("last_heartbeat_at", ""))]
        if alarm:
            parts.append(anchor_alarms.wake_block(alarm))
        missed = "" if dry else anchor_alarms.missed_block(self.db_path)   # told once — a dry run must not use it up
        if missed:
            parts.append(missed)
        if kind != "room":   # v1.31: the notebook handed back — state age, lines whose "tomorrow" has passed, open memo lines
            nb = anchor_notebook.status(self.db_path, self.pinned_dir, now)
            if nb:
                parts.append(nb)
        if kind == "room":
            pass   # the time line only: anything else in the user slot reads as someone speaking
        elif kind == "journal":
            parts.append(anchor_journal.day_digest(self.db_path, now.strftime("%Y-%m-%d")))
        else:
            parts.append("Memories (wakeup bundle):\n" + wakeup_digest(self.handle_tool))
            bird = anchor_newspaper.status_line(self.db_path)
            if bird and bird not in parts[-1]:
                parts.append(bird)
            mail = anchor_courier.status_line(self.db_path, now)   # v1.32
            if mail:
                parts.append(mail)
            prev = last_heartbeat(self.db_path)
            if prev:
                parts.append("Your previous heartbeat, verbatim:\n" + prev)
        return "\n\n".join(parts)

    def beat(self, kind: str = "heartbeat", now: datetime = None, alarm: dict = None, dry: bool = False) -> dict:
        now = now or datetime.now()
        self._kind = kind
        self._journal_written = False
        tools = self.tools + ([anchor_room.LEAVE_TOOL] if kind == "room" else [])
        system, user = self.system(kind), self.user(kind, now, alarm, dry=dry)
        if dry:
            return {"dry": True, "system": system, "user": user, "tools": [t["name"] for t in tools]}
        try:
            res = anchor_agent.run_turn(self.upstream, system, user, tools, self._exec, max_turns=self.max_turns,
                                        stop_tools=(anchor_room.LEAVE_TOOL["name"],) if kind == "room" else (),
                                        wrap_up=kind != "room")   # v1.34: a room line is speech, not a recap
        except Exception as e:
            log_line(self.db_path, {"kind": kind, "error": f"{type(e).__name__}: {e}"})
            raise
        text = res.get("text", "")
        path = ""
        if kind == "heartbeat":
            if text:
                path = append_heartbeat(self.db_path, now, text)
        elif kind == "room":
            if text:
                path = anchor_room.append(self.db_path, now, text)
                if self.room_store:   # opt-in: also keep the line as a memory, so the chat side can find it by search
                    try:
                        label = self.room_name or "room"
                        self.handle_tool("store_memory", {"text": f"[{label} {now.strftime('%Y-%m-%d %H:%M')}] {text}", "tag": "room"})
                    except Exception as e:
                        log_line(self.db_path, {"kind": "room", "error": f"store failed (file kept): {type(e).__name__}: {e}"})
        else:
            # v1.34: a refused write_journal (door sign in the text, empty content) used to count as written
            if text and not self._journal_written:
                anchor_journal.write(self.db_path, text + "\n\n(kept by presence from the reply; write_journal was not called)",
                                     now.strftime("%Y-%m-%d"))
                path = os.path.join(anchor_journal.journal_dir(self.db_path), f"{now.strftime('%Y-%m-%d')}.md")
        st = load_state(self.db_path)
        if kind == "heartbeat":
            st["last_heartbeat_at"] = now.isoformat(timespec="minutes")
        elif kind == "room":
            st["last_room_at"] = now.isoformat(timespec="minutes")
        save_state(self.db_path, st)
        if alarm:
            anchor_alarms.mark_fired(self.db_path, alarm["id"], now)
        log_line(self.db_path, {"kind": kind, "alarm": (alarm or {}).get("id"), "turns": res.get("turns"),
                                "tools": [t["tool"] for t in res["trace"]], "chars": len(text), "stopped": res.get("stopped"),
                                "file": path, **({"error": res["error"]} if res.get("error") else {})})
        return {"text": text, "trace": res["trace"], "file": path, "turns": res.get("turns"), "stopped": res.get("stopped")}


# ── scheduler ─────────────────────────────────────────────────────────────────

BEAT_HOLD_MIN = 15


def beat_held(st: dict, now: datetime) -> bool:
    """v1.34: after a heartbeat / alarm / journal turn fails before anything happened, the scheduler
    waits BEAT_HOLD_MIN minutes instead of retrying on every poll (each try is a paid model call)."""
    hold = st.get("beat_hold_until")
    return bool(hold) and now < datetime.fromisoformat(hold)


def _hold_beats(db_path: str) -> None:
    st = load_state(db_path)
    st["beat_hold_until"] = (datetime.now() + timedelta(minutes=BEAT_HOLD_MIN)).isoformat(timespec="minutes")
    save_state(db_path, st)


def _guarded(p: "Presence", kind: str, now: datetime, alarm: dict = None, slot: str = None, key: str = None) -> dict:
    try:
        return p.beat(kind, now, alarm=alarm)
    except anchor_agent.NoUpstream:
        raise
    except Exception:
        _hold_beats(p.db_path)
        if slot and key:   # keep the slot due after the hold (see slots_due)
            st = load_state(p.db_path)
            st.setdefault(f"{key}_retry", {})[slot] = True
            save_state(p.db_path, st)
        raise


def room_due(p: Presence, now: datetime, st: dict) -> str:
    """'' when a room beat should run now, else the reason it does not."""
    if not p.room_every:
        return "off"
    hold = st.get("room_hold_until")
    if hold and now < datetime.fromisoformat(hold):
        return "holding after a failed beat"
    last = st.get("last_room_at")
    if last and (now - datetime.fromisoformat(last)) < timedelta(minutes=p.room_every):
        return "not yet"
    if anchor_room.talked_recently(p.db_path, now, p.idle_min):
        return "in conversation"
    return ""


def paper_tick(db_path: str, now: datetime, paper_at: list, st: dict, fly=None) -> list:
    """Send the bird for every --paper-at slot that has come (no model needed), then clear expired papers."""
    out = []
    for slot in slots_due(now, paper_at, st, key="paper_fired"):
        try:
            r = (fly or anchor_newspaper.fly)(db_path)
            out.append(r)
            log_line(db_path, {"kind": "newspaper", "file": r.get("path", ""), "items": len(r.get("items") or []), "note": r.get("note", "")})
        except Exception as e:
            log_line(db_path, {"kind": "newspaper", "error": f"{type(e).__name__}: {e}"})
        st2 = load_state(db_path); st2.setdefault("paper_fired", {})[slot] = True; save_state(db_path, st2)
    if paper_at:
        try:
            anchor_newspaper.expire(db_path, now.date())
        except Exception:
            pass
    return out


def mail_tick(db_path: str, now: datetime, every_min: int, st: dict, scan=None) -> dict:
    """Scan the mailbox every N minutes (no model). Returns the scan result, or {} when it is not time."""
    if not every_min or not anchor_courier.enabled():
        return {}
    last = st.get("last_mail_scan_at")
    if last and (now - datetime.fromisoformat(last)) < timedelta(minutes=every_min):
        return {}
    st2 = load_state(db_path); st2["last_mail_scan_at"] = now.isoformat(timespec="minutes"); save_state(db_path, st2)
    try:
        r = (scan or anchor_courier.scan)(db_path)
    except Exception as e:
        log_line(db_path, {"kind": "mail", "error": f"{type(e).__name__}: {e}"})
        return {}
    if r.get("new") or r.get("errors") or r.get("error"):
        log_line(db_path, {"kind": "mail", "new": len(r.get("new") or []), "unanswered": r.get("unanswered", 0),
                           "held": r.get("held", 0), **({"error": r.get("error") or f"{r['errors']} message(s) unreadable"} if r.get("error") or r.get("errors") else {})})
    return r


def run_loop(p: Presence, times: list, every_min: int, quiet, journal_at, poll_sec: int = 60, paper_at: list = None,
             mail_every: int = 0):
    print(f"[presence] running: times={times or '-'} every={every_min or '-'} quiet={quiet} journal_at={journal_at} "
          f"room_every={p.room_every or '-'} paper_at={paper_at or '-'}", flush=True)
    while True:
        now = datetime.now()
        st = load_state(p.db_path)
        try:
            if paper_at:
                for r in paper_tick(p.db_path, now, paper_at, st):
                    print(f"[presence] newspaper: {r.get('path') or r.get('note')}", flush=True)
            mr = mail_tick(p.db_path, now, mail_every, st)
            if mr.get("new"):
                print(f"[presence] mail: {len(mr['new'])} new ({mr.get('unanswered', 0)} for the AI, {mr.get('held', 0)} held)", flush=True)
            if not is_quiet(now, quiet) and not beat_held(st, now):
                for a in anchor_alarms.due(p.db_path, now):
                    print(f"[presence] alarm {a['id']} rings", flush=True)
                    _guarded(p, "room" if a.get("where") == "room" else "heartbeat", now, alarm=a)
                    now = datetime.now()
                if times:
                    for slot in slots_due(now, times, st):
                        print(f"[presence] heartbeat (slot {slot})", flush=True)
                        _guarded(p, "heartbeat", now, slot=slot, key="fired")
                        st = load_state(p.db_path); st.setdefault("fired", {})[slot] = True
                        st.get("fired_retry", {}).pop(slot, None); save_state(p.db_path, st)
                elif every_min:
                    last = st.get("last_heartbeat_at")
                    if not last or (now - datetime.fromisoformat(last)) >= timedelta(minutes=every_min):
                        print("[presence] heartbeat (interval)", flush=True)
                        _guarded(p, "heartbeat", now)
                if journal_at:
                    for slot in slots_due(now, [journal_at], st, key="journal_fired"):
                        print(f"[presence] journal (slot {slot})", flush=True)
                        _guarded(p, "journal", now, slot=slot, key="journal_fired")
                        st = load_state(p.db_path); st.setdefault("journal_fired", {})[slot] = True
                        st.get("journal_fired_retry", {}).pop(slot, None); save_state(p.db_path, st)
                if not room_due(p, datetime.now(), load_state(p.db_path)):
                    print("[presence] room", flush=True)
                    try:
                        p.beat("room", datetime.now())
                    except anchor_agent.NoUpstream:
                        raise
                    except Exception:   # a failed beat is not retried every poll: each try is a paid model call
                        st = load_state(p.db_path)
                        st["room_hold_until"] = (datetime.now() + timedelta(minutes=15)).isoformat(timespec="minutes")
                        save_state(p.db_path, st)
                        raise
        except anchor_agent.NoUpstream as e:
            print(f"[presence] {e}", flush=True)
            return
        except Exception as e:
            print(f"[presence] turn failed: {type(e).__name__}: {e}", flush=True)
        time.sleep(poll_sec)


def build(db_path: str, pinned_dir: str = None, upstream: anchor_agent.Upstream = None, default_min: int = None,
          max_turns: int = 8, **room) -> Presence:
    import anchor_mcp
    tools, handle_tool, _mem = anchor_mcp.create_server(db_path, pinned_dir=pinned_dir)
    return Presence(db_path, pinned_dir or os.path.join(db_path, "pinned"), upstream or anchor_agent.Upstream(),
                    tools, handle_tool, default_min=default_min, max_turns=max_turns, **room)


def main():
    ap = argparse.ArgumentParser(description="Anchor presence: heartbeat, journal, alarms, room, newspaper")
    ap.add_argument("--db-path", default="./anchor_data")
    ap.add_argument("--pinned-dir", default=None, help="default <db-path>/pinned")
    ap.add_argument("--times", default="", help="heartbeat times, e.g. 07:00,11:00,15:00,19:00,23:00")
    ap.add_argument("--every", type=int, default=0, help="or: a heartbeat every N minutes")
    ap.add_argument("--quiet", default="0-6", help="hours with no beats and no alarms, e.g. 0-6 ('' = none)")
    ap.add_argument("--journal-at", default="", help="daily journal turn, e.g. 23:30")
    ap.add_argument("--room-every", type=int, default=0, help="a room beat every N minutes (0 = no room)")
    ap.add_argument("--room-name", default=os.getenv("ANCHOR_ROOM_NAME", ""), help="what the door sign calls the room")
    ap.add_argument("--idle-min", type=int, default=20, help="the room waits while the transcript has a line this recent")
    ap.add_argument("--room-store", action="store_true", help="also store each room line as a memory (tag: room)")
    ap.add_argument("--paper-at", default="", help="send the bird at these times, e.g. 06:00,18:00 (no model needed)")
    ap.add_argument("--mail-every", type=int, default=0, help="scan the mailbox every N minutes (needs ANCHOR_MAIL_*; no model)")
    ap.add_argument("--once", choices=["heartbeat", "journal", "room", "paper"], help="run one turn now and exit")
    ap.add_argument("--dry", action="store_true", help="with --once: print the prompt, call nothing")
    ap.add_argument("--max-turns", type=int, default=8)
    args = ap.parse_args()
    times = parse_times(args.times)
    journal_at = parse_times(args.journal_at)[0] if args.journal_at.strip() else None
    default_min = args.every or (int(24 * 60 / len(times)) if times else None)
    paper_at = parse_times(args.paper_at)
    if args.once == "paper":
        r = anchor_newspaper.fly(args.db_path, dry=args.dry)
        print(json.dumps({"path": r["path"], "items": [it.get("title") for it in r["items"]], "note": r["note"]}, ensure_ascii=False, indent=1))
        return
    upstream = anchor_agent.Upstream()
    needs_model = bool(args.once or times or args.every or journal_at or args.room_every)
    if needs_model and not args.dry and not upstream.ready():
        print("no upstream model configured: set ANCHOR_UPSTREAM_URL and ANCHOR_UPSTREAM_MODEL "
              "(and ANCHOR_UPSTREAM_KEY if needed). Nothing runs without one.", file=sys.stderr)
        sys.exit(2)
    p = build(args.db_path, args.pinned_dir, upstream, default_min=default_min, max_turns=args.max_turns,
              room_name=args.room_name, room_every=args.room_every or None, idle_min=args.idle_min, room_store=args.room_store)
    if args.once:
        res = p.beat(args.once, dry=args.dry)
        if args.dry:
            print("=== SYSTEM ===\n" + res["system"] + "\n\n=== USER ===\n" + res["user"] + "\n\n=== TOOLS ===\n" + ", ".join(res["tools"]))
        else:
            print(json.dumps({k: v for k, v in res.items() if k != "trace"}, ensure_ascii=False, indent=1))
            print(f"tools called: {[t['tool'] for t in res['trace']]}")
        return
    if not times and not args.every and not journal_at and not args.room_every and not paper_at and not args.mail_every:
        print("give --times or --every (and/or --journal-at, --room-every, --paper-at, --mail-every), or --once", file=sys.stderr)
        sys.exit(2)
    run_loop(p, times, args.every, parse_quiet(args.quiet), journal_at, paper_at=paper_at, mail_every=args.mail_every)


if __name__ == "__main__":
    main()
