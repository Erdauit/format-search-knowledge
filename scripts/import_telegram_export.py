"""Turn Telegram Desktop chat exports into inbox files. No API keys needed.

In Telegram Desktop (https://desktop.telegram.org):
1. Join a public chat of a shop, marketplace or delivery service. For a channel,
   open its comments: they live in the channel's discussion group, join that.
2. In the chat: menu (three dots) -> Export chat history. Untick photos, videos,
   voice messages, stickers and files; format: Machine-readable JSON; pick a period.
3. Move the export folder (ChatExport_<date>) into data/raw/telegram_exports/.
   Some chats forbid saving content; Telegram then offers no export, skip them.

Run:
    python scripts/import_telegram_export.py

Every result.json under the given paths (default data/raw/telegram_exports/) is
read. Only public groups and channels are used: a personal chat or a private group
in an export is skipped unless --any-type is given. Messages from users that contain
a complaint keyword become rows of data/raw/inbox_tg_<chat>.xlsx; then run
scripts/prepare.py. Re-importing a newer export of the same chat replaces its
inbox file; labels already in the labeling sheet are kept.
"""
import argparse
import datetime
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fsk.data import INBOX_COLUMNS, RAW, write_xlsx  # noqa: E402
from fsk.telegram import PUBLIC_TYPES, export_candidates, export_chats  # noqa: E402


def main(args):
    files = []
    for path in map(Path, args.paths):
        if path.is_file():
            files.append(path)
        elif path.is_dir():
            files += sorted(path.rglob("result.json"))
    if not files:
        sys.exit(f"No result.json found in {', '.join(args.paths)}. See the top of this file.")

    today = datetime.date.today().isoformat()
    total = 0
    for file in files:
        export = json.loads(file.read_text(encoding="utf-8"))
        for chat in export_chats(export):
            name = chat.get("name") or str(chat.get("id", "unknown"))
            kind = chat.get("type", "")
            if kind not in PUBLIC_TYPES and not args.any_type:
                print(f"  {name}: skipped ({kind or 'unknown type'}, not public)")
                continue
            rows = export_candidates(chat, today)
            slug = re.sub(r"\W+", "_", name).strip("_")[:40] or str(chat.get("id", "chat"))
            out = Path(args.raw) / f"inbox_tg_{slug}.xlsx"
            write_xlsx(out, rows, INBOX_COLUMNS, widths={"text": 70, "notes": 30})
            total += len(rows)
            print(f"  {name}: {len(chat.get('messages', []))} messages, {len(rows)} candidates -> {out.name}")
    print(f"{total} candidates in total. Next: python scripts/prepare.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="*", default=[str(RAW / "telegram_exports")],
                        help="export folders or result.json files")
    parser.add_argument("--raw", default=str(RAW), help="where to write the inbox files")
    parser.add_argument("--any-type", action="store_true", help="also read personal chats and private groups")
    main(parser.parse_args())
