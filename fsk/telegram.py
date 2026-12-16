"""Finding complaint candidates in Telegram messages.

Used by scripts/import_telegram_export.py (Telegram Desktop exports, no API keys)
and scripts/collect_telegram.py (Telegram API).
"""
import re

# Word stems that signal a delivery problem, matched in lowercase text.
# Kazakh stems include consonant alternation (кешік / кешіг).
KEYWORDS = {
    "damaged": [
        "сломан", "разбит", "поврежд", "треснут", "помят", "порван", "не работает", "брак",
        "сынған", "сынып", "бүлінген", "жарылған", "майысқан", "жыртылған", "істемейді",
    ],
    "late": [
        "не пришл", "не пришел", "не пришёл", "не доставил", "задерж", "опозд",
        "до сих пор нет", "где посылк", "где моя посылк", "где мой заказ", "когда привез",
        "потерял", "келмеді", "келген жоқ", "кешік", "кешіг", "әлі жоқ", "жеткізілме",
        "жеткізбе", "жоғалды", "жоғалып", "қашан келеді",
    ],
    "wrong_item": [
        "не тот", "не ту ", "не та ", "перепутал", "другой размер", "другого размера",
        "не хватает", "недолож", "некомплект", "прислали другой",
        "басқа тауар", "басқасын", "өлшемі", "сәйкес емес", "жетіспей", "толық емес",
    ],
}
PATTERN = re.compile("|".join(re.escape(k) for stems in KEYWORDS.values() for k in stems))

# Chat types of a Telegram Desktop export that are public. Personal chats, private
# groups and saved messages are never read unless asked for explicitly.
PUBLIC_TYPES = {"public_supergroup", "public_channel"}


def looks_like_complaint(text):
    return bool(PATTERN.search(text.lower()))


def message_text(text):
    """Text of an exported message: a string, or a list of strings and {"text": ...} parts."""
    if isinstance(text, str):
        return text
    return "".join(part if isinstance(part, str) else part.get("text", "") for part in text)


def export_chats(export):
    """The chats in a Telegram Desktop JSON export (result.json): either a single
    chat ("Export chat history") or a whole account ("Export Telegram data")."""
    if "messages" in export:
        return [export]
    chats = export.get("chats", {}).get("list", [])
    return chats + export.get("left_chats", {}).get("list", [])


def export_candidates(chat, collected_at):
    """Inbox rows for the messages of one exported chat that look like complaints.

    Skipped: service messages, forwarded messages, messages sent via bots and
    messages not sent by a user (channel posts, anonymous admins).
    """
    name = chat.get("name") or str(chat.get("id", "unknown"))
    rows = []
    for msg in chat.get("messages", []):
        if msg.get("type") != "message" or msg.get("forwarded_from") or msg.get("via_bot"):
            continue
        sender = str(msg.get("from_id", ""))
        if not sender.startswith("user"):
            continue
        text = message_text(msg.get("text", "")).strip()
        if not text or not looks_like_complaint(text):
            continue
        rows.append({
            "text": text,
            "source_type": "telegram",
            "source_ref": f"telegram:{name}",
            "author": f"tg:{sender}",
            "raw_file": "",
            "collected_at": collected_at,
            "notes": f"msg_id={msg.get('id')} date={str(msg.get('date', ''))[:10]}",
        })
    return rows
