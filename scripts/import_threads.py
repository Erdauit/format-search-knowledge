"""Turn Threads search results, copied by hand, into an inbox file.

Threads forbids automated collection (robots.txt), so a person collects:
1. Search on threads.com in your browser, e.g. "казпочта", "сынып келді",
   "пришел не тот размер". Scroll until the results stop being relevant.
2. Select the results (or the whole page: Ctrl+A) and copy (Ctrl+C).
3. Paste into a new text file in data/raw/threads/, one file per search, e.g.
   data/raw/threads/kazpost.txt, saved as UTF-8 (Notepad does this by default).

Run:
    python scripts/import_threads.py

Every .txt file in data/raw/threads/ is split into posts, and all posts go into
data/raw/inbox_threads.xlsx (re-created on every run, so add files and re-run).
Then run scripts/prepare.py: posts found by several searches are added once.
With --keywords, only posts containing a complaint keyword are kept.
"""
import argparse
import datetime
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fsk.data import INBOX_COLUMNS, RAW, write_xlsx  # noqa: E402
from fsk.telegram import looks_like_complaint  # noqa: E402
from fsk.threads import addressed_brand, describe, split_posts  # noqa: E402


def main(args):
    folder = Path(args.folder)
    files = sorted(folder.glob("*.txt")) if folder.is_dir() else []
    if not files:
        folder.mkdir(parents=True, exist_ok=True)
        sys.exit(f"No .txt files in {folder}. See the top of this file.")

    today = datetime.date.today().isoformat()
    rows = []
    for file in files:
        posts = split_posts(file.read_text(encoding="utf-8-sig"))
        kept = [p for p in posts if not args.keywords or looks_like_complaint(p["text"])]
        for post in kept:
            brand = addressed_brand(post["text"])
            extra = describe(post)
            rows.append({
                "text": post["text"],
                "source_type": "post",
                "source_ref": "post:threads" + (f":{brand}" if brand else ""),
                "author": f"threads:{post['username']}",
                "raw_file": "",
                "collected_at": today,
                "notes": f"{file.name}, post {post['post_id'] or '?'}, posted {post['time']} before {today}"
                         + (f", {extra}" if extra else ""),
            })
        note = "" if posts else "  <- no posts found: was the whole result list copied?"
        print(f"  {file.name}: {len(posts)} posts, {len(kept)} kept{note}")

    out = Path(args.out)
    write_xlsx(out, rows, INBOX_COLUMNS, widths={"text": 70, "notes": 30})
    print(f"{len(rows)} posts written to {out}. Next: python scripts/prepare.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", nargs="?", default=str(RAW / "threads"), help="folder with the copied .txt files")
    parser.add_argument("--out", default=str(RAW / "inbox_threads.xlsx"))
    parser.add_argument("--keywords", action="store_true", help="keep only posts with a complaint keyword")
    main(parser.parse_args())
