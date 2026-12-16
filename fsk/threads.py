"""Split text copied by hand from a Threads search page into posts.

The person collecting opens a search in their browser, selects the results and
copies them into a .txt file. Nothing here accesses Threads: its robots.txt
forbids automated collection.

In the copied text a post looks like this (a mention is a link, so it gets lines
of its own; photo counters such as "1 / 2" and reply and like counts follow the
text):

    some_user
    5 дн.
    Где моя посылка?
    @qazpost
     уже две недели жду
    3
    7

Some programs paste the same page with its links kept, as [text](url): the
username and the time are then links, and a topic tag may stand between them.

    [some_user](https://www.threads.com/%40some_user)
    [казпочта](https://www.threads.com/search?q=...&serp_type=tags)
    [5 дн.](https://www.threads.com/%40some_user/post/AbC123)
    Где моя посылка?

Both forms are read. From the second one the post id is kept as well.

A counter such as "1 / 2" below a post's text counts either the posts of a
thread the author wrote in several parts or the photos of a carousel; the copy
does not say which. Consecutive posts of one author numbered k / n and k+1 / n
are parts of one thread and are joined into one post (the labeling guide joins
an author's consecutive posts too). Any other counter is reported, so whoever
labels the post checks whether its text is cut off.
"""
import re

from .data import BRANDS, MENTION

# Threads usernames: lowercase Latin letters, digits, dots and underscores.
USERNAME = re.compile(r"^(?=[a-z0-9._]*[a-z])[a-z0-9._]{1,30}$")
TIME = re.compile(
    r"^(?:\d+\s*(?:сек|мин|ч|дн|нед|сағ|күн|апта|s|m|h|d|w)\.?"
    r"|\d{1,2}[./]\d{1,2}[./]\d{2,4}|вчера|кеше|yesterday)$",
    re.IGNORECASE,
)
COUNT = re.compile(r"^[\d\s.,/]+(?:\s*(?:тыс\.?|млн|мың|k|m))?$", re.IGNORECASE)
LINK = re.compile(r"\[([^\]]*)\]\([^)\s]*\)")
# A link to a profile inside a post is a mention, even when its text lacks the @.
PROFILE_LINK = re.compile(r"\[@?([\w.]+)\]\(https?://(?:www\.)?threads\.(?:com|net)/(?:@|%40)[\w.]+/?\)")
POST_ID = re.compile(r"/post/([\w-]+)")
# A line that is only a link to a search: a topic tag or a place under a post.
SEARCH_LINK = re.compile(r"^\[[^\]]*\]\(https?://(?:www\.)?threads\.(?:com|net)/search\?[^)\s]*\)$")
# The first line of a reply: "В ответ @someone", or a reply to a deleted or hidden post.
REPLY = re.compile(
    r"^(?:(?:в ответ|replying to)\s+@([\w.]+)|ответ на недоступную публикацию|reply to an unavailable post)$",
    re.IGNORECASE,
)
# A line that is only a link to a profile, its text the handle: a username line
# even when the handle has no letters (2026.847).
PROFILE_LINE = re.compile(r"^\[([\w.]+)\]\(https?://(?:www\.)?threads\.(?:com|net)/(?:@|%40)([\w.]+)/?\)$")
# The part counter after a post's text, "1 / 2", over one or three lines.
PART = re.compile(r"(?<![\d/])(\d+)\s*/\s*(\d+)(?![\d/])")
# Where the results end: the block of suggested accounts and the page footer.
STOP = re.compile(r"^(?:рекомендуемые подписки|suggested for you|\*?\s*©)", re.IGNORECASE)
UI_LINES = {
    "перевести", "показать перевод", "аудару", "translate", "see translation",
    "ещё", "еще", "more", "автор", "author", "·",
}
MENTION_LINE = re.compile(r"^@[\w.]+$")


def join_lines(lines):
    """Join a post's lines, gluing a mention to the text around it."""
    out, glue_next = "", False
    for line in lines:
        s = line.strip()
        if not s:
            glue_next = False
            if out and not out.endswith("\n"):
                out += "\n"
            continue
        is_mention = bool(MENTION_LINE.match(s))
        if not out:
            out = s
        elif is_mention or glue_next or line[:1].isspace():
            out = out.rstrip() + " " + s
        else:
            out = out.rstrip(" ") + "\n" + s
        glue_next = is_mention
    return out.strip()


def split_posts(text):
    """Posts in copied search results, as dicts with:

    username, time, text;
    post_id: empty if the copy has no links, "A+B" for joined parts;
    reply_to: the handle in "В ответ @..." (lowercase), or "";
    part: (first, last, total) for a post in numbered parts, else None.

    A post starts at a username line followed, within two lines, by a time line,
    and ends at the next post or at the suggested-accounts block. Everything
    outside posts (page header, suggestions, footer) is dropped, as are the counter
    lines after each post, tag and place links, and interface words such as
    "Перевести". Several pages pasted into one file are read one after another.
    """
    raw_lines = text.splitlines()
    lines = [LINK.sub(r"\1", line) for line in raw_lines]
    body_lines = [
        None if SEARCH_LINK.match(line.strip()) else LINK.sub(r"\1", PROFILE_LINK.sub(r"@\1", line))
        for line in raw_lines
    ]
    stops = [i for i, line in enumerate(lines) if STOP.match(line.strip())]
    starts = []
    for i, line in enumerate(lines):
        profile = PROFILE_LINE.match(raw_lines[i].strip())
        is_profile = bool(profile) and profile.group(1).lower() == profile.group(2).lower()
        if not (USERNAME.match(line.strip()) or is_profile):
            continue
        following = [j for j in range(i + 1, min(i + 4, len(lines))) if lines[j].strip()][:2]
        for j in following:
            if TIME.match(lines[j].strip()):
                starts.append((i, j))
                break
    posts = []
    for k, (i, j) in enumerate(starts):
        end = starts[k + 1][0] if k + 1 < len(starts) else len(lines)
        end = min([end] + [s for s in stops if s > j])
        body = [
            line for line in body_lines[j + 1:end]
            if line is not None and line.strip().lower() not in UI_LINES
        ]
        reply_to = ""
        first = next((n for n, line in enumerate(body) if line.strip()), None)
        reply = REPLY.match(body[first].strip()) if first is not None else None
        if reply:
            reply_to = (reply.group(1) or "?").lower()  # "?": the post replied to is not shown
            del body[first]
        tail = []
        while body and (not body[-1].strip() or COUNT.match(body[-1].strip())):
            tail.append(body.pop().strip())
        counter = PART.search(" ".join(reversed(tail)))
        part = None
        if counter and 1 <= int(counter.group(1)) <= int(counter.group(2)) and int(counter.group(2)) > 1:
            part = (int(counter.group(1)), int(counter.group(1)), int(counter.group(2)))
        post_text = join_lines(body)
        post_id = POST_ID.search(raw_lines[j])
        if post_text:
            posts.append({
                "username": lines[i].strip(),
                "time": lines[j].strip(),
                "post_id": post_id.group(1) if post_id else "",
                "text": post_text,
                "reply_to": reply_to,
                "part": part,
            })
    return join_parts(posts)


def join_parts(posts):
    """Join consecutive numbered parts of one author's post (k / n, then k+1 / n)."""
    out = []
    for post in posts:
        prev = out[-1] if out else None
        if (prev and prev["part"] and post["part"] and prev["username"] == post["username"]
                and post["part"][2] == prev["part"][2] and post["part"][0] == prev["part"][1] + 1):
            prev["text"] += "\n" + post["text"]
            prev["post_id"] = "+".join(x for x in (prev["post_id"], post["post_id"]) if x)
            prev["part"] = (prev["part"][0], post["part"][1], prev["part"][2])
            continue
        out.append(post)
    return out


def describe(post):
    """A short note on what the copy lacks or is: a reply, an incomplete post."""
    notes = []
    if post["reply_to"] and post["reply_to"] != post["username"]:
        notes.append("a reply to another post")
    if post["part"]:
        first, last, total = post["part"]
        if first == 1 and last == total:
            notes.append(f"parts 1-{total} of {total}, joined")
        elif first == last == 1:
            notes.append(f"counter 1 / {total}: check whether the text goes on in a part not copied")
        else:
            parts = f"part {first}" if first == last else f"parts {first}-{last}"
            notes.append(f"{parts} of {total}: other parts are not in the copy")
    return ", ".join(notes)


def addressed_brand(text):
    """The first company handle mentioned in the text, without the @, or ""."""
    for match in MENTION.finditer(text):
        handle = match.group(0)[1:].lower()
        if any(brand in handle for brand in BRANDS):
            return handle
    return ""
