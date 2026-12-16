"""Collect complaint candidates from public Telegram chats through the Telegram API.

Without API keys, use Telegram Desktop's export and scripts/import_telegram_export.py
instead. This script uses the official Telegram API through Telethon. Setup, once:

1. Get your own api_id and api_hash at https://my.telegram.org (API development tools).
2. Put them in a file named .env in the repository root (it is git-ignored):
       TG_API_ID=1234567
       TG_API_HASH=0123456789abcdef0123456789abcdef
3. List public chats or channels, one @username per line, in data/raw/telegram_chats.txt.
   For a channel, its discussion group is scanned, because comments live there.
4. pip install telethon

Run:
    python scripts/collect_telegram.py --limit 3000

The first run asks for your phone number and the login code in this terminal; the
session file is kept in data/raw/ (git-ignored). The script reads the last --limit
messages of every chat and keeps those containing a complaint keyword. Output:
data/raw/inbox_telegram_<date>.xlsx. It holds raw text and sender ids, so it never
leaves data/raw/: prepare.py hashes the sender ids and masks the text, and every
row is then checked by hand.
"""
import argparse
import asyncio
import datetime
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fsk.data import INBOX_COLUMNS, RAW, ROOT, write_xlsx  # noqa: E402
from fsk.telegram import looks_like_complaint  # noqa: E402


def load_env(path):
    """Read KEY=VALUE lines from a .env file, if it exists."""
    values = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip()
    return values


async def scan_chat(client, name, limit, today):
    from telethon.tl.functions.channels import GetFullChannelRequest

    entity = await client.get_entity(name)
    if getattr(entity, "broadcast", False):
        full = await client(GetFullChannelRequest(entity))
        linked_id = full.full_chat.linked_chat_id
        entity = next((c for c in full.chats if c.id == linked_id), None)
        if entity is None:
            print(f"  {name}: channel without comments, skipped")
            return []

    rows, scanned = [], 0
    async for msg in client.iter_messages(entity, limit=limit):
        scanned += 1
        text = msg.message or ""
        if not text or msg.fwd_from or msg.sender_id is None:
            continue  # no text, a forwarded channel post, or an anonymous sender
        if getattr(msg.sender, "bot", False):
            continue
        if not looks_like_complaint(text):
            continue
        rows.append({
            "text": text,
            "source_type": "telegram",
            "source_ref": f"telegram:{name}",
            "author": f"tg:{msg.sender_id}",
            "raw_file": "",
            "collected_at": today,
            "notes": f"msg_id={msg.id} date={msg.date:%Y-%m-%d}",
        })
    print(f"  {name}: scanned {scanned} messages, kept {len(rows)}")
    return rows


async def main(args):
    from telethon import TelegramClient

    env = {**load_env(ROOT / ".env"), **os.environ}
    api_id, api_hash = env.get("TG_API_ID"), env.get("TG_API_HASH")
    if not api_id or not api_hash:
        sys.exit("Set TG_API_ID and TG_API_HASH in .env (see the top of this file).")

    chats_file = Path(args.chats)
    if not chats_file.exists():
        chats_file.parent.mkdir(parents=True, exist_ok=True)
        chats_file.write_text("# One public chat or channel per line, e.g. @some_shop_chat\n", encoding="utf-8")
        sys.exit(f"Created {chats_file}: add chats to it and run again.")
    chats = []
    for line in chats_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            chats.append(line.lstrip("@"))
    today = datetime.date.today().isoformat()

    rows = []
    async with TelegramClient(str(RAW / "telegram"), int(api_id), api_hash) as client:
        client.flood_sleep_threshold = 120  # wait out short rate limits automatically
        for name in chats:
            try:
                rows += await scan_chat(client, name, args.limit, today)
            except Exception as error:  # one unreachable chat must not stop the run
                print(f"  {name}: skipped ({type(error).__name__}: {error})")

    if not chats:
        sys.exit(f"{chats_file} lists no chats.")
    out = Path(args.out or RAW / f"inbox_telegram_{today}.xlsx")
    write_xlsx(out, rows, INBOX_COLUMNS, widths={"text": 70, "notes": 30})
    print(f"{len(rows)} candidates written to {out}. Next: python scripts/prepare.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--chats", default=str(RAW / "telegram_chats.txt"), help="file with one @username per line")
    parser.add_argument("--limit", type=int, default=3000, help="messages to read per chat")
    parser.add_argument("--out", help="output file (default: data/raw/inbox_telegram_<date>.xlsx)")
    asyncio.run(main(parser.parse_args()))
