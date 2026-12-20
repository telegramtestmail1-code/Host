# hosting_bot.py
import os
import sys
import asyncio
import sqlite3
import logging
import signal
import subprocess
import time
import re
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict

from telethon import TelegramClient, events, Button
from telethon.errors import (
    SessionPasswordNeededError,
    PhoneCodeInvalidError,
    PhoneCodeExpiredError,
    PasswordHashInvalidError,
    PhoneNumberInvalidError,
    FloodWaitError,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
log = logging.getLogger("hosting-bot")

# -------- Config --------
BOT_TOKEN = os.environ["HOST_BOT_TOKEN"]
BOT_API_ID = int(os.environ["TG_API_ID"])
BOT_API_HASH = os.environ["TG_API_HASH"]
BASE_DIR = Path(os.environ.get("HOST_BASE_DIR", "./hosted_instances")).resolve()
DB_PATH = BASE_DIR / "hosting.db"
USERBOT_SCRIPT = Path(os.environ.get("USERBOT_SCRIPT", "./Delta_userbot_heartbeat_updated.py")).resolve()
ADMIN_IDS = {int(x) for x in os.environ.get("HOST_ADMIN_IDS", "").split(",") if x.strip()}
MAX_INSTANCES_PER_USER = int(os.environ.get("MAX_INSTANCES_PER_USER", "20"))

BASE_DIR.mkdir(parents=True, exist_ok=True)

# -------- Database --------
def db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn

def init_db():
    with db() as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            user_id INTEGER PRIMARY KEY,
            username TEXT,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS instances (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            owner_id INTEGER NOT NULL,
            label TEXT NOT NULL,
            session_path TEXT NOT NULL,
            data_dir TEXT NOT NULL,
            log_path TEXT NOT NULL,
            pid INTEGER,
            status TEXT NOT NULL DEFAULT 'stopped',
            created_at TEXT NOT NULL,
            started_at TEXT,
            UNIQUE(owner_id, label)
        );
        """)

# -------- Login state machine --------
# login_state[uid] = {
#   "step": "phone" | "code" | "password" | "finalize",
#   "client": TelegramClient,
#   "phone": str,
#   "phone_code_hash": str,
#   "label": str,
#   "session_path": Path,
# }
login_state: Dict[int, dict] = {}

# -------- Bot client (in-memory session is fine; bot reauth via token) --------
bot = TelegramClient(BASE_DIR / "hosting_bot.session", BOT_API_ID, BOT_API_HASH)

# -------- Helpers --------
def instance_paths(owner_id: int, label: str):
    data_dir = BASE_DIR / f"user_{owner_id}" / f"inst_{label}"
    session_path = data_dir / "hosted.session"
    log_path = BASE_DIR / "logs" / f"user_{owner_id}_{label}.log"
    return data_dir, session_path, log_path

def user_instance_count(user_id: int) -> int:
    with db() as conn:
        return conn.execute(
            "SELECT COUNT(*) AS n FROM instances WHERE owner_id=?", (user_id,)
        ).fetchone()["n"]

def get_instance(owner_id: int, label: str) -> Optional[sqlite3.Row]:
    with db() as conn:
        return conn.execute(
            "SELECT * FROM instances WHERE owner_id=? AND label=?",
            (owner_id, label),
        ).fetchone()

def list_instances(owner_id: int):
    with db() as conn:
        return conn.execute(
            "SELECT * FROM instances WHERE owner_id=? ORDER BY id", (owner_id,)
        ).fetchall()

def update_pid(inst_id: int, pid: Optional[int], status: str, started: bool = False):
    with db() as conn:
        if started:
            conn.execute(
                "UPDATE instances SET pid=?, status=?, started_at=? WHERE id=?",
                (pid, status, datetime.utcnow().isoformat(), inst_id),
            )
        else:
            conn.execute(
                "UPDATE instances SET pid=?, status=? WHERE id=?",
                (pid, status, inst_id),
            )

HEARTBEAT_TIMEOUT = int(os.environ.get("HOST_HEARTBEAT_TIMEOUT", "240"))
STARTUP_GRACE = int(os.environ.get("HOST_STARTUP_GRACE", "180"))
RESTART_WINDOW = 600
MAX_RESTARTS = 5


def heartbeat_path(row: sqlite3.Row) -> Path:
    return Path(row["data_dir"]) / "host_heartbeat.txt"


def heartbeat_is_stale(row: sqlite3.Row) -> bool:
    """Return True only after startup grace and when child heartbeat is stale."""
    path = heartbeat_path(row)
    if not path.exists():
        started = row["started_at"]
        if not started:
            return False
        try:
            age = (datetime.utcnow() - datetime.fromisoformat(started)).total_seconds()
        except (TypeError, ValueError):
            return False
        return age > STARTUP_GRACE
    try:
        return time.time() - path.stat().st_mtime > HEARTBEAT_TIMEOUT
    except OSError:
        return True


def is_running(pid: Optional[int]) -> bool:
    """Check process existence and reject Linux zombie processes."""
    if not pid or pid <= 0:
        return False
    try:
        # /proc is available on the Linux hosts used for deployment. In stat,
        # the process state follows the final ')' because comm may contain spaces.
        stat_path = Path(f"/proc/{pid}/stat")
        if stat_path.exists():
            raw = stat_path.read_text(encoding="utf-8")
            closing = raw.rfind(")")
            if closing >= 0:
                fields_after_comm = raw[closing + 1:].strip().split()
                if fields_after_comm and fields_after_comm[0] == "Z":
                    return False
        os.kill(pid, 0)
        return True
    except (ProcessLookupError, PermissionError, OSError):
        return False

# -------- Process manager --------
def spawn_instance(row: sqlite3.Row) -> int:
    inst_id = row["id"]
    data_dir = Path(row["data_dir"])
    data_dir.mkdir(parents=True, exist_ok=True)
    log_path = Path(row["log_path"])
    log_path.parent.mkdir(parents=True, exist_ok=True)
    session_path = Path(row["session_path"])
    if not session_path.exists():
        update_pid(inst_id, None, "missing_session")
        raise RuntimeError(f"Session file missing: {session_path}")

    env = os.environ.copy()
    # The userbot reads TG_SESSION as an absolute path when TG_SESSION_STRING is absent.
    env["TG_SESSION"] = str(session_path)
    env["TG_SESSION_STRING"] = ""  # ensure string mode is off
    env["TG_API_ID"] = str(BOT_API_ID)
    env["TG_API_HASH"] = BOT_API_HASH
    env["RAILWAY_VOLUME_MOUNT_PATH"] = str(data_dir)  # approval file lives here
    env["APPROVED_USERS"] = ""
    hb_path = heartbeat_path(row)
    hb_path.unlink(missing_ok=True)
    env["HOST_HEARTBEAT_FILE"] = str(hb_path)

    log_fh = open(log_path, "ab", buffering=0)
    log_fh.write(f"\n===== spawn {datetime.utcnow().isoformat()} =====\n".encode())

    try:
        proc = subprocess.Popen(
            [sys.executable, str(USERBOT_SCRIPT)],
            env=env,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            cwd=str(data_dir),
            start_new_session=True,
        )
    finally:
        # The child keeps its inherited descriptor; the host must close its copy.
        log_fh.close()
    update_pid(inst_id, proc.pid, "starting", started=True)
    log.info("Spawned instance %s (owner=%s) pid=%s session=%s",
             inst_id, row["owner_id"], proc.pid, session_path)
    return proc.pid

def stop_instance(row: sqlite3.Row):
    pid = row["pid"]
    if pid and is_running(pid):
        try:
            os.killpg(os.getpgid(pid), signal.SIGTERM)
            import time
            for _ in range(20):
                if not is_running(pid):
                    break
                time.sleep(0.25)
            if is_running(pid):
                os.killpg(os.getpgid(pid), signal.SIGKILL)
        except ProcessLookupError:
            pass
    update_pid(row["id"], None, "stopped")

async def restore_instances():
    """Restore instances whose previous host process is no longer alive."""
    with db() as conn:
        rows = conn.execute("SELECT * FROM instances WHERE status IN ('running','starting')").fetchall()
    for row in rows:
        if is_running(row["pid"]):
            log.info("Instance %s already alive (pid %s)", row["id"], row["pid"])
            continue
        try:
            spawn_instance(row)
            log.info("Restored instance %s", row["id"])
        except Exception as exc:
            log.exception("Restore failed for %s: %s", row["id"], exc)
            update_pid(row["id"], None, "failed")

async def supervisor():
    """Restart dead children and children that stop reporting Telegram health."""
    backoff: Dict[int, list] = {}
    while True:
        await asyncio.sleep(15)
        try:
            with db() as conn:
                rows = conn.execute(
                    "SELECT * FROM instances WHERE status IN ('running','starting')"
                ).fetchall()
            for row in rows:
                pid_alive = is_running(row["pid"])
                stale = pid_alive and heartbeat_is_stale(row)
                if pid_alive and not stale:
                    continue

                now = datetime.utcnow()
                hist = backoff.setdefault(row["id"], [])
                hist[:] = [t for t in hist if (now - t).total_seconds() < RESTART_WINDOW]
                if len(hist) >= MAX_RESTARTS:
                    update_pid(row["id"], None, "unhealthy" if stale else "crashed")
                    log.error("Instance %s exceeded restart limit; stopped", row["id"])
                    try:
                        await bot.send_message(
                            row["owner_id"],
                            f"⚠️ Instance `{row['label']}` stopped after repeated failures.\n"
                            f"Check `/logs {row['label']}` before starting it again.",
                        )
                    except Exception:
                        pass
                    continue

                if stale:
                    log.warning("Instance %s heartbeat stale; restarting PID %s", row["id"], row["pid"])
                    try:
                        os.killpg(os.getpgid(row["pid"]), signal.SIGTERM)
                        for _ in range(20):
                            if not is_running(row["pid"]):
                                break
                            await asyncio.sleep(0.25)
                        if is_running(row["pid"]):
                            os.killpg(os.getpgid(row["pid"]), signal.SIGKILL)
                    except (ProcessLookupError, PermissionError):
                        pass
                else:
                    log.warning("Instance %s process died; restarting", row["id"])

                hist.append(now)
                try:
                    spawn_instance(row)
                except Exception:
                    log.exception("Respawn failed for %s", row["id"])
                    update_pid(row["id"], None, "failed")
        except Exception:
            log.exception("supervisor error")

# -------- UI --------
def main_menu(user_id: int) -> str:
    instances = list_instances(user_id)
    lines = ["🎙️ **VC Booster Hosting**\n"]
    if not instances:
        lines.append("_No instances yet._")
    else:
        for r in instances:
            alive = is_running(r["pid"])
            state = ("🟢 healthy" if alive and not heartbeat_is_stale(r)
                     else "🟠 checking" if alive else f"🔴 {r['status']}")
            lines.append(f"• `{r['label']}` — {state} (pid {r['pid'] or '—'})")
    lines.append("\nUse the buttons below.")
    return "\n".join(lines)

def instance_buttons(user_id: int):
    rows = []
    for r in list_instances(user_id):
        running = is_running(r["pid"])
        rows.append([
            Button.inline(
                ("⏹ Stop " if running else "▶️ Start ") + r["label"],
                f"{'stop' if running else 'start'}:{r['label']}".encode(),
            ),
            Button.inline(f"📜 Logs {r['label']}", f"logs:{r['label']}".encode()),
            Button.inline(f"🗑 Delete {r['label']}", f"del:{r['label']}".encode()),
        ])
    return rows

# -------- Commands --------
@bot.on(events.NewMessage(pattern=r"^/start$"))
async def cmd_start(event):
    uid = event.sender_id
    with db() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO users(user_id, username, created_at) VALUES(?,?,?)",
            (uid, event.sender.username or "", datetime.utcnow().isoformat()),
        )
    await event.respond(
        "👋 Welcome to the VC Booster hosting service.\n\n"
        "Commands:\n"
        "`/host <label>` — add a new hosted account\n"
        "`/myhosts` — manage your hosted accounts\n"
        "`/logs <label>` — recent log lines\n"
        "`/remove <label>` — delete a hosted account\n"
        "`/cancel` — abort a login in progress\n\n"
        f"Limit: {MAX_INSTANCES_PER_USER} hosted accounts per Telegram user.",
    )

@bot.on(events.NewMessage(pattern=r"^/host(?:\s+(.+))?$"))
async def cmd_host(event):
    uid = event.sender_id
    if uid in login_state:
        return await event.respond("⚠️ A login is already in progress. Use /cancel first.")

    label = (event.pattern_match.group(1) or "").strip()
    if not label:
        return await event.respond("Usage: `/host <label>` (e.g. `/host main`)")
    if not label.isalnum() or len(label) > 24:
        return await event.respond("Label must be alphanumeric, ≤ 24 chars.")
    if get_instance(uid, label):
        return await event.respond(f"❌ You already have an instance named `{label}`.")
    if user_instance_count(uid) >= MAX_INSTANCES_PER_USER:
        return await event.respond(
            f"❌ Limit reached ({MAX_INSTANCES_PER_USER}). Remove one with `/remove` first."
        )

    data_dir, session_path, log_path = instance_paths(uid, label)
    data_dir.mkdir(parents=True, exist_ok=True)

    client = TelegramClient(str(session_path), BOT_API_ID, BOT_API_HASH)
    await client.connect()

    login_state[uid] = {
        "step": "phone",
        "client": client,
        "label": label,
        "session_path": session_path,
    }
    await event.respond(
        "📱 Send the phone number in international format (e.g. `+14155552671`).\n"
        "`/cancel` to abort."
    )

@bot.on(events.NewMessage(pattern=r"^/cancel$"))
async def cmd_cancel(event):
    uid = event.sender_id
    state = login_state.pop(uid, None)
    if state:
        try:
            await state["client"].disconnect()
        except Exception:
            pass
        # Remove the half-written session file so it doesn't leak into the DB.
        try:
            Path(state["session_path"]).unlink(missing_ok=True)
        except Exception:
            pass
        await event.respond("❌ Login cancelled.")
    else:
        await event.respond("Nothing to cancel.")

@bot.on(events.NewMessage(pattern=r"^/myhosts$"))
async def cmd_myhosts(event):
    uid = event.sender_id
    await event.respond(main_menu(uid), buttons=instance_buttons(uid) or None)

@bot.on(events.NewMessage(pattern=r"^/logs(?:\s+(.+))?$"))
async def cmd_logs(event):
    uid = event.sender_id
    label = (event.pattern_match.group(1) or "").strip()
    if not label:
        return await event.respond("Usage: `/logs <label>`")
    row = get_instance(uid, label)
    if not row:
        return await event.respond(f"❌ No instance named `{label}`.")
    path = Path(row["log_path"])
    if not path.exists():
        return await event.respond("No logs yet.")
    tail = path.read_bytes()[-3500:].decode(errors="replace")
    await event.respond(f"📜 **Last logs for** `{label}`:\n```\n{tail}\n```")

@bot.on(events.NewMessage(pattern=r"^/remove(?:\s+(.+))?$"))
async def cmd_remove(event):
    uid = event.sender_id
    label = (event.pattern_match.group(1) or "").strip()
    if not label:
        return await event.respond("Usage: `/remove <label>`")
    row = get_instance(uid, label)
    if not row:
        return await event.respond(f"❌ No instance named `{label}`.")
    stop_instance(row)
    session_path = Path(row["session_path"])
    try:
        session_path.unlink(missing_ok=True)
    except Exception:
        pass
    with db() as conn:
        conn.execute("DELETE FROM instances WHERE id=?", (row["id"],))
    await event.respond(f"🗑 Removed `{label}`, deleted its session file, and stopped it.")

# -------- Stateful login --------
@bot.on(events.NewMessage())
async def login_flow(event):
    uid = event.sender_id
    state = login_state.get(uid)
    if not state:
        return
    text = (event.raw_text or "").strip()
    step = state["step"]
    client = state["client"]

    if step == "phone":
        # Validate E.164 before making any Telegram login/code request.
        phone = re.sub(r"[\s().-]", "", text)
        if not re.fullmatch(r"\+[1-9]\d{7,14}", phone):
            return await event.respond(
                "❌ Invalid phone number. Use international format, e.g. `+14155552671`."
            )
        try:
            sent = await client.send_code_request(phone)
        except PhoneNumberInvalidError:
            return await event.respond("❌ Invalid phone number. Try again.")
        except FloodWaitError as e:
            login_state.pop(uid, None)
            await client.disconnect()
            return await event.respond(f"⏳ Flood wait: {e.seconds}s. Try later.")
        state["phone"] = phone
        state["phone_code_hash"] = sent.phone_code_hash
        state["step"] = "code"
        await event.respond(
            "📩 Code sent. Enter it as `1 2 3 4 5` (spaces are fine). `/cancel` to abort."
        )
        return

    if step == "code":
        code = text.replace(" ", "")
        try:
            await client.sign_in(
                phone=state["phone"],
                code=code,
                phone_code_hash=state["phone_code_hash"],
            )
        except SessionPasswordNeededError:
            state["step"] = "password"
            return await event.respond("🔒 2FA password required. Send your password.")
        except PhoneCodeInvalidError:
            return await event.respond("❌ Invalid code. Try again.")
        except PhoneCodeExpiredError:
            login_state.pop(uid, None)
            await client.disconnect()
            Path(state["session_path"]).unlink(missing_ok=True)
            return await event.respond("⌛ Code expired. Start again with `/host`.")
        await finalize_login(event, uid, client, state["label"], state["session_path"])
        return

    if step == "password":
        try:
            await client.sign_in(password=text)
        except PasswordHashInvalidError:
            return await event.respond("❌ Wrong password. Try again.")
        await finalize_login(event, uid, client, state["label"], state["session_path"])
        return

async def finalize_login(event, uid: int, client: TelegramClient, label: str, session_path: Path):
    try:
        me = await client.get_me()
        await client.disconnect()  # session file is fully written at this point

        data_dir, _, log_path = instance_paths(uid, label)
        data_dir.mkdir(parents=True, exist_ok=True)
        log_path.parent.mkdir(parents=True, exist_ok=True)

        with db() as conn:
            cur = conn.execute(
                """INSERT INTO instances
                   (owner_id, label, session_path, data_dir, log_path, created_at)
                   VALUES(?,?,?,?,?,?)""",
                (uid, label, str(session_path), str(data_dir),
                 str(log_path), datetime.utcnow().isoformat()),
            )
            inst_id = cur.lastrowid

        row = get_instance(uid, label)
        spawn_instance(row)
        login_state.pop(uid, None)

        await event.respond(
            f"✅ Hosted account created!\n\n"
            f"Label: `{label}`\n"
            f"Telegram account: @{me.username or me.id}\n"
            f"Instance ID: {inst_id}\n"
            f"Session file: `{session_path.name}`\n\n"
            "The userbot is now running. Open a chat with that account itself "
            "and send `.vchelp`.\n"
            "Use `/myhosts` to manage it.",
        )
    except Exception as exc:
        log.exception("finalize_login failed")
        login_state.pop(uid, None)
        try:
            await client.disconnect()
        except Exception:
            pass
        await event.respond(f"❌ Login failed: {exc}")

# -------- Buttons --------
@bot.on(events.CallbackQuery())
async def on_button(event):
    uid = event.sender_id
    action, _, label = event.data.decode().partition(":")
    row = get_instance(uid, label)
    if not row:
        return await event.answer("Instance not found.", alert=True)

    if action == "start":
        if is_running(row["pid"]):
            return await event.answer("Already running.", alert=True)
        try:
            spawn_instance(get_instance(uid, label))
        except Exception as exc:
            return await event.answer(f"Spawn failed: {exc}", alert=True)
        await event.answer("Starting…")
        await event.edit(main_menu(uid), buttons=instance_buttons(uid) or None)
    elif action == "stop":
        stop_instance(row)
        await event.answer("Stopped.")
        await event.edit(main_menu(uid), buttons=instance_buttons(uid) or None)
    elif action == "logs":
        path = Path(row["log_path"])
        tail = path.read_bytes()[-3500:].decode(errors="replace") if path.exists() else "No logs."
        # Send logs as a normal chat message; callback alerts truncate long tracebacks.
        await event.answer("Logs sent in chat.")
        await event.respond(
            f"📜 **Recent logs — {label}**\n```\n{tail}\n```"
        )
    elif action == "del":
        stop_instance(row)
        Path(row["session_path"]).unlink(missing_ok=True)
        with db() as conn:
            conn.execute("DELETE FROM instances WHERE id=?", (row["id"],))
        await event.answer("Deleted.")
        await event.edit(main_menu(uid), buttons=instance_buttons(uid) or None)

# -------- Boot --------
async def main():
    init_db()
    await bot.start(bot_token=BOT_TOKEN)
    log.info("Hosting bot online.")
    await restore_instances()
    asyncio.create_task(supervisor())
    await bot.run_until_disconnected()

if __name__ == "__main__":
    asyncio.run(main())