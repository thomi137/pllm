#!/usr/bin/env python3
"""Fetch the corpus for pllm from Project Gutenberg.

    fetch_corpus.py works.txt data/corpus/      build from the curated list
    fetch_corpus.py --from-manifest data/corpus/   rebuild from recorded ids

Writes one .txt per work with the boilerplate stripped, plus a manifest.md
recording byte count, Gutenberg id and fetch date. Standard library only.

Building resolves each entry against Project Gutenberg's own catalogue,
downloaded once as a CSV and cached: a work is looked up by author and title
rather than by a hard-coded number, so the wrong book can never end up in the
corpus. A line that cannot be resolved is reported, not silently skipped.

Rebuilding reads the ids out of an existing manifest.md and downloads those
directly. It needs no catalogue and does not depend on titles staying stable,
which makes it the reproducible path: the manifest is the record of what a
checkpoint was trained on. A rebuild also reports any work whose byte count
has changed since the manifest was written.

Only gutenberg.org is contacted. A third-party search index in front of it
would be one more thing that can be down, and the point of the manifest is
that the corpus can be rebuilt.
"""

import argparse
import csv
import datetime
import re
import ssl
import sys
import time
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path

CATALOG_URL = "https://www.gutenberg.org/cache/epub/feeds/pg_catalog.csv"
TEXT_URL = "https://www.gutenberg.org/ebooks/{id}.txt.utf-8"
UA = {"User-Agent": "pllm-corpus-fetch/2.1 (learning project)"}

CHUNK = 64 * 1024
CATALOG_MAX_AGE_DAYS = 30
LANGUAGE = "de"

CERT_HINT = """\
TLS certificate verification failed.

On macOS the python.org framework build ships its own OpenSSL, which does not
read the system keychain. Run the installer's certificate script once:

    /Applications/Python\\ 3.13/Install\\ Certificates.command

Or, if that path does not exist:

    python3 -m pip install --upgrade certifi
    export SSL_CERT_FILE=$(python3 -m certifi)

Do not disable verification: this script downloads text whose provenance the
manifest is supposed to record."""

# Gutenberg's wrapper text. Everything before START and from END is dropped.
RE_START = re.compile(
    r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*",
    re.IGNORECASE,
)
RE_END = re.compile(
    r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*",
    re.IGNORECASE,
)
# Older files use different markers, in both languages.
RE_START_OLD = re.compile(r"\*END\*THE SMALL PRINT.*?\n", re.IGNORECASE | re.DOTALL)
RE_END_OLD = re.compile(
    r"\n(?:End of (?:the |this )?Project Gutenberg"
    r"|Ende (?:dieses|des) Project(?:s)? Gutenberg"
    r"|This and all associated files)",
    re.IGNORECASE,
)

# Transcriber's notes. German files carry them under their own heading, often
# once at the front and again at the end. The heading must stand alone on its
# line: the same words occur inside the front note as a cross-reference
# ("Weitere Anmerkungen zur Transkription finden sich am Ende des Buches"),
# and cutting from there would take real text with it.
# One manifest row: | name | bytes | id | title |
RE_ROW = re.compile(r"^\|\s*([^|]+?)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(.*?)\s*\|$")

MIN_KEPT = 0.5           # a strip that drops more than half the book is a bug
MIN_BYTES = 10_000       # and so is a book that ends up shorter than this

NOTE_MAX = 2500          # characters; a longer block is prose, not a note

RE_CREDIT = re.compile(
    r"\A\s*(?:Produced (?:by|from)|E-?text (?:prepared|produced) by"
    r"|This e-?text was prepared|Prepared by)\b.*?(?:\n[ \t]*\n|\Z)",
    re.IGNORECASE | re.DOTALL,
)

# The headings a transcriber's note is announced by.
NOTE_HEAD = (r"(?:Weitere[ \t]+)?"
             r"(?:Anmerkungen? zur Transkription"
             r"|Anmerkungen des (?:Bearbeiters|Setzers|Transkribenten)"
             r"|Transcriber'?s? Notes?)")

# Either bracketed, in which case the note may run on after the colon and the
# closing bracket ends it, or standing alone on its line.
RE_NOTE = re.compile(
    r"^[ \t]*(?:"
    r"\[[ \t]*" + NOTE_HEAD + r"[ \t]*:?"
    r"|" + NOTE_HEAD + r"[ \t]*:?[ \t]*$"
    r")",
    re.IGNORECASE | re.MULTILINE,
)


class FatalError(RuntimeError):
    """A failure that will repeat for every work, so the run should stop."""


# --- progress ---------------------------------------------------------------
# Interim states are rewritten in place on a terminal and suppressed entirely
# when the output is redirected, so a log file holds one line per work rather
# than a few hundred carriage returns.

TTY = sys.stdout.isatty()
_held = 0          # length of the line currently held open, for padding


def status(msg: str, final: bool = False) -> None:
    global _held
    if TTY:
        pad = " " * max(0, _held - len(msg))
        print(f"\r{msg}{pad}", end="\n" if final else "", flush=True)
        _held = 0 if final else len(msg)
    elif final:
        print(msg, flush=True)


def size(n: int) -> str:
    return f"{n/1024/1024:.1f} MB" if n >= 1024 * 1024 else f"{n/1024:.0f} KB"


# --- fetching ---------------------------------------------------------------

def get(url: str, tries: int = 3, label: str | None = None) -> bytes:
    """GET with a few retries, since the service rate-limits.

    With a label, the download reports bytes received as it goes. A
    certificate failure is not transient: retrying it three times per work
    only delays an error message that is the same every time, so it raises
    FatalError instead.
    """
    last = None
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=60) as resp:
                declared = resp.headers.get("Content-Length")
                total = int(declared) if declared else None

                parts, got = [], 0
                while chunk := resp.read(CHUNK):
                    parts.append(chunk)
                    got += len(chunk)
                    if label:
                        of = f" of {size(total)}" if total else ""
                        status(f"{label} {size(got)}{of}")
                return b"".join(parts)

        except urllib.error.URLError as exc:
            if isinstance(exc.reason, ssl.SSLCertVerificationError):
                raise FatalError(CERT_HINT) from exc
            last = exc
        except TimeoutError as exc:
            last = exc

        if attempt + 1 < tries:
            if label:
                status(f"{label} retry {attempt + 1}/{tries - 1}")
            time.sleep(2 * (attempt + 1))

    raise RuntimeError(str(last))


def fetch_text(book_id: int, label: str, raw_path: Path) -> str:
    """Download, keep the untouched text, return the cleaned one.

    The raw copy exists so that the stripping rules can be changed without
    downloading ten megabytes again: see --reclean. Cleaning is lossy and
    gets revised, downloading is neither.
    """
    raw = get(TEXT_URL.format(id=book_id), label=label)
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.write_bytes(raw)
    return strip_boilerplate(raw.decode("utf-8", errors="replace"))


# --- catalogue --------------------------------------------------------------

def load_catalog(path: Path) -> list[dict]:
    """Return the German-language entries of Gutenberg's catalogue.

    About 20 MB, cached: it changes slowly, and the rebuild path does not
    need it at all. Delete the file to force a refresh.
    """
    fresh = False
    if path.exists():
        age = time.time() - path.stat().st_mtime
        fresh = age < CATALOG_MAX_AGE_DAYS * 86400
        if not fresh:
            print(f"catalogue is {age/86400:.0f} days old, refreshing")

    if not fresh:
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            raw = get(CATALOG_URL, label="catalogue")
        except FatalError:
            raise
        except Exception as exc:                      # noqa: BLE001
            if path.exists():
                print(f"refresh failed ({exc}), using the cached copy")
            else:
                raise FatalError(
                    f"could not download the catalogue: {exc}\n\n"
                    f"Check that {CATALOG_URL} is reachable. Project Gutenberg\n"
                    f"blocks German IP addresses; a VPN that exits in Germany\n"
                    f"will fail here."
                ) from exc
        else:
            path.write_bytes(raw)
            status(f"catalogue {size(len(raw))} cached", final=True)

    rows = []
    with path.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if row.get("Language") == LANGUAGE and row.get("Type") == "Text":
                rows.append({
                    "id": int(row["Text#"]),
                    "title": row.get("Title", ""),
                    "authors": row.get("Authors", ""),
                })
    return rows


def resolve(catalog: list[dict], author: str,
            title: str) -> tuple[int, str] | None:
    """Find a work in the catalogue. Returns (id, catalogue title).

    An exact title match wins. Otherwise the shortest title containing the
    wanted one wins, which picks 'Effi Briest' over a collected edition that
    merely mentions it. The author's surname must appear either way.
    """
    wanted = keys(title)
    surname = keys(author.split()[-1])

    exact, partial = [], []
    for row in catalog:
        # The author field is 'Mann, Thomas, 1875-1955', so the surname is a
        # substring of it, never equal to it.
        if not any(s in a for s in surname for a in keys(row["authors"])):
            continue
        have = keys(row["title"])
        if have & wanted:
            exact.append(row)
        elif any(w in h for w in wanted for h in have):
            partial.append(row)

    pool = exact or partial
    if not pool:
        return None
    best = min(pool, key=lambda r: (len(r["title"]), r["id"]))
    return best["id"], best["title"]


def keys(s: str) -> set[str]:
    """Comparison keys for a title or an author.

    Two of them, because German titles reach the catalogue in more than one
    spelling. NFKD decomposes 'ä' into 'a' plus a combining mark, which the
    ASCII filter then drops, but it leaves 'ß' intact — so 'Der Prozeß' and
    'Der Prozess' would not match on one key alone. The second key spells the
    umlauts out, which catches catalogue entries written 'Koenigliche'.
    """
    low = s.lower()
    stripped = unicodedata.normalize("NFKD", low.replace("ß", "ss"))
    stripped = "".join(c for c in stripped if not unicodedata.combining(c))

    spelled = low
    for a, b in (("ä", "ae"), ("ö", "oe"), ("ü", "ue"), ("ß", "ss")):
        spelled = spelled.replace(a, b)

    return {re.sub(r"[^a-z0-9]+", "", k) for k in (stripped, spelled)} - {""}


def norm(s: str) -> str:
    """One canonical key, for slugs."""
    s = unicodedata.normalize("NFKD", s.lower().replace("ß", "ss"))
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", "", s)


# --- cleaning ---------------------------------------------------------------

def strip_boilerplate(text: str) -> str:
    """Remove Gutenberg's header and footer.

    This is the same class of fault as the sentence ids in the Leipzig corpus:
    text the tokenizer never trained on otherwise becomes a frequent pattern.
    If the header cannot be located the file is rejected rather than taken
    unchecked.
    """
    # Windows line ends first: every rule below keys on "\n", and a "\r"
    # sitting between a heading and its line end defeats all of them. The
    # control-character pass further down is too late for that.
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    raw = text

    m = RE_START.search(text)
    if m:
        text = text[m.end():]
    else:
        m = RE_START_OLD.search(text)
        if m:
            text = text[m.end():]
        else:
            raise ValueError("start marker not found")

    m = RE_END.search(text)
    if m:
        text = text[: m.start()]
    else:
        m = RE_END_OLD.search(text)
        if m:
            text = text[: m.start()]

    text = RE_CREDIT.sub("", text, count=1)
    text = strip_notes(text)

    # Some files open with a bracketed note instead of a headed one.
    text = re.sub(r"\A\s*\[[^\]]{0,2000}\]\s*", "", text)

    # Tabs and C0/C1 control characters are artefacts of the transcription or
    # of a mis-decoded source byte, never content. A tab becomes a space so
    # that word boundaries survive; the rest are dropped.
    text = text.replace("\t", " ")
    text = "".join(c for c in text
                   if c == "\n" or unicodedata.category(c) != "Cc")

    # Collapse runs of blank lines to one. This happens last, because
    # strip_notes relies on those runs to find where a note ends.
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = text.strip() + "\n"

    # A stripping rule that eats the book must fail loudly. Eleven files were
    # once written out at one byte each and the corpus check called them ok,
    # because nothing compared the result against the input.
    if len(text) < MIN_BYTES or len(text) < MIN_KEPT * len(raw):
        raise ValueError(
            f"stripped to {len(text)} characters from {len(raw)}: "
            f"a rule removed the text itself, not the boilerplate")
    return text


def strip_notes(text: str) -> str:
    """Remove transcriber's notes from the head and the tail.

    The tail is handled first and by truncation: a heading in the second half
    runs to the end of the file. Only then is the head looked at, so that the
    front note's cross-reference to the back one disappears with the block
    that contains it.

    Where a head note ends is decided by indentation, not by blank lines.
    German Gutenberg files indent the note's paragraphs and leave the prose
    flush left, and the note is sometimes wrapped in square brackets instead.
    A heading whose block cannot be delimited is left alone and reported by
    check_corpus.py: mangling the opening chapter would be the worse outcome.
    """
    # The midpoint is computed once. Recomputing it after a truncation walks
    # the cut backwards through the book: each cut moves the midpoint left,
    # which pulls an earlier heading into the "tail" half, and a file with a
    # head note ends up truncated at offset 0. That bug emptied eleven files.
    half = len(text) // 2
    tail = [m.start() for m in RE_NOTE.finditer(text) if m.start() > half]
    if tail:
        text = text[: min(tail)]

    pos = 0
    while (m := RE_NOTE.search(text, pos)):
        end = note_block_end(text, m)
        if end is None:
            pos = m.end()
        else:
            text = text[: m.start()] + text[end:]
            pos = 0
    return text


def note_block_end(text: str, m: "re.Match[str]") -> int | None:
    """Index just past the note that starts at m, or None if undecidable."""
    if "[" in m.group(0):
        close = text.find("]", m.end())
        return close + 1 if close != -1 else None

    i = text.find("\n", m.end())
    if i == -1:
        return len(text)

    # An indented block is the note's own; the first flush-left line is prose.
    # Where nothing is indented the note is one flush paragraph, so the cut
    # ends at the blank line after it. NOTE_MAX caps both: a heading whose
    # block runs longer than that is prose and is left alone.
    i += 1
    indented = False
    body = False
    start = i
    while i < len(text) and i - start < NOTE_MAX:
        j = text.find("\n", i)
        if j == -1:
            j = len(text)
        line = text[i:j]
        if not line.strip():
            if body and not indented:
                return j + 1
            i = j + 1
            continue
        if line[:1] in " \t":
            indented = True
            body = True
            i = j + 1
            continue
        if indented:
            break
        body = True
        i = j + 1

    if i - start >= NOTE_MAX:
        return None

    return i if body else None


def slug(author: str, title: str) -> str:
    a = re.sub(r"[^a-z0-9]+", "-", norm(author))[:20]
    t = re.sub(r"[^a-z0-9]+", "-", norm(title))[:40]
    return f"{a}-{t}".strip("-")


# --- manifest ---------------------------------------------------------------

def parse_works(path: Path) -> list[tuple[str, str, int | None]]:
    """Read works.txt. Returns (author, title, optional Gutenberg id)."""
    works = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 2:
            print(f"  skipped, no '|': {line}", file=sys.stderr)
            continue
        author, title = parts[0], parts[1]
        gid = None
        for extra in parts[2:]:
            m = re.fullmatch(r"id\s*=\s*(\d+)", extra)
            if m:
                gid = int(m.group(1))
        works.append((author, title, gid))
    return works


def parse_manifest(path: Path) -> list[tuple[str, int, int, str]]:
    """Read manifest.md. Returns (name, recorded bytes, id, title)."""
    if not path.exists():
        raise FatalError(f"no manifest at {path}\n\n"
                         f"Build the corpus first:\n"
                         f"    fetch_corpus.py works.txt {path.parent}")
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        m = RE_ROW.match(line.strip())
        if m:
            rows.append((m[1], int(m[2]), int(m[3]), m[4]))
    if not rows:
        raise FatalError(f"{path} holds no table rows")
    return rows


def write_manifest(path: Path, rows: list[tuple[str, int, int, str]],
                   source: str) -> None:
    """Write manifest.md as a Markdown table.

    Markdown rather than TSV, because a delimiter should be visible. This
    project owes its most instructive bug to an invisible tab (Leipzig:
    id<TAB>sentence), and CSV would break on titles such as 'Irrungen,
    Wirrungen'. The table also renders on GitHub and in the book as it
    stands, with no reformatting.
    """
    # Raw integers, no thousands separator: the file is read by machines as
    # well, and right alignment makes the magnitude visible without one.
    header = ("Datei", "Bytes", "Gutenberg-ID", "Titel")
    cells = [header] + [(n, str(b), str(g), t) for n, b, g, t in rows]
    width = [max(len(row[i]) for row in cells) for i in range(4)]

    def line(row) -> str:
        return "| " + " | ".join(
            row[i].ljust(width[i]) if i in (0, 3) else row[i].rjust(width[i])
            for i in range(4)
        ) + " |"

    sep = "|" + "|".join(
        (":" + "-" * (width[i] + 1) if i in (0, 3)
         else "-" * (width[i] + 1) + ":")
        for i in range(4)
    ) + "|"

    total = sum(b for _, b, _, _ in rows)
    today = datetime.date.today().isoformat()

    out = [
        "# Corpus manifest",
        "",
        f"Built on {today} from {source} by `fetch_corpus.py`.",
        "",
        line(header),
        sep,
        *(line(r) for r in cells[1:]),
        "",
        f"**{len(rows)} works, {total/1024/1024:.2f} MB.**",
        "",
    ]
    path.write_text("\n".join(out), encoding="utf-8")


# --- the two modes ----------------------------------------------------------

def build(works_file: Path, out_dir: Path) -> int:
    works = parse_works(works_file)
    count = len(works)
    digits = len(str(count))

    catalog = load_catalog(out_dir / "pg_catalog.csv")
    print(f"{len(catalog)} German works in the catalogue, "
          f"{count} listed in {works_file}\n")

    rows: list[tuple[str, int, int, str]] = []
    failed: list[tuple[str, str]] = []
    started = time.time()

    for i, (author, title, gid) in enumerate(works, 1):
        head = f"[{i:>{digits}}/{count}] {author}: {title}"
        try:
            found = (gid, title) if gid else resolve(catalog, author, title)
            if not found:
                failed.append((f"{author}: {title}", "not in the catalogue"))
                status(f"{head} - NOT FOUND", final=True)
                continue

            book_id, real_title = found
            name = slug(author, title)
            text = fetch_text(book_id, head, out_dir / 'raw' / f'{name}.txt')

            (out_dir / f"{name}.txt").write_text(text, encoding="utf-8")

            n = len(text.encode("utf-8"))
            rows.append((name, n, book_id, real_title))
            status(f"{head} - {size(n)}, id {book_id}", final=True)

        except FatalError:
            status("", final=True)
            raise
        except Exception as exc:                      # noqa: BLE001
            failed.append((f"{author}: {title}", str(exc)))
            status(f"{head} - ERROR: {exc}", final=True)

        time.sleep(0.5)       # stay polite to the server

    write_manifest(out_dir / "manifest.md", rows, f"`{works_file.name}`")
    report(rows, count, failed, time.time() - started, out_dir)
    return 1 if failed else 0


def rebuild(out_dir: Path) -> int:
    """Re-download the works an existing manifest records.

    Byte counts are compared against the manifest. A difference means the
    text on Gutenberg changed since the corpus was built, which invalidates
    every checkpoint trained on it, so it is reported rather than absorbed.
    """
    recorded = parse_manifest(out_dir / "manifest.md")
    count = len(recorded)
    digits = len(str(count))
    print(f"{count} works recorded in {out_dir / 'manifest.md'}\n")

    rows: list[tuple[str, int, int, str]] = []
    failed: list[tuple[str, str]] = []
    changed: list[tuple[str, int, int]] = []
    started = time.time()

    for i, (name, was, book_id, title) in enumerate(recorded, 1):
        head = f"[{i:>{digits}}/{count}] {name}"
        try:
            text = fetch_text(book_id, head, out_dir / 'raw' / f'{name}.txt')
            (out_dir / f"{name}.txt").write_text(text, encoding="utf-8")

            n = len(text.encode("utf-8"))
            rows.append((name, n, book_id, title))
            if n == was:
                status(f"{head} - {size(n)}, unchanged", final=True)
            else:
                changed.append((name, was, n))
                status(f"{head} - {size(n)}, CHANGED (was {was} bytes)",
                       final=True)

        except FatalError:
            status("", final=True)
            raise
        except Exception as exc:                      # noqa: BLE001
            failed.append((name, str(exc)))
            status(f"{head} - ERROR: {exc}", final=True)

        time.sleep(0.5)

    write_manifest(out_dir / "manifest.md", rows, "recorded ids")
    report(rows, count, failed, time.time() - started, out_dir)

    if changed:
        print(f"\n{len(changed)} works changed on Gutenberg since the "
              f"manifest was written:")
        for name, was, now in changed:
            print(f"  {name}: {was} -> {now} bytes")
        print("\nCheckpoints trained on the old corpus no longer match it.")
    return 1 if (failed or changed) else 0


def search(out_dir: Path, needle: str, author_only: bool = False) -> int:
    """List catalogue entries matching a word, so an id can be filled in.

    Gutenberg catalogues a work under the title of the edition it scanned, so
    a German text can sit under an English title: "Grimms' Fairy Tales" with
    Language=de. Title matching fails for exactly the works that were
    translated most, which is why ids can be pinned in works.txt.

    author_only restricts the match to the author field. German surnames are
    common title words - "Mann" matches hundreds of titles - so searching an
    author by name is close to useless without it.
    """
    catalog = load_catalog(out_dir / "pg_catalog.csv")
    want = keys(needle)

    def matches(r: dict) -> bool:
        fields = keys(r["authors"])
        if not author_only:
            fields = fields | keys(r["title"])
        return any(w in h for w in want for h in fields)

    hits = [r for r in catalog if matches(r)]
    where = "author" if author_only else "catalogue"
    if not hits:
        print(f"no German {where} entry matches {needle!r}")
        return 1

    hits.sort(key=lambda r: (r["authors"], r["title"]))
    print(f"{len(hits)} matches for {needle!r} in the {where}:\n")

    shown = hits[:80]
    w_id = max(len(str(r["id"])) for r in shown)
    w_au = min(28, max(len(short_author(r["authors"])) for r in shown))
    for r in shown:
        au = short_author(r["authors"])
        print(f"  id={r['id']:<{w_id}}  {au[:w_au]:<{w_au}}  {r['title']}")
    if len(hits) > len(shown):
        print(f"\n  ... and {len(hits) - len(shown)} more; narrow the search")

    print("\nPin an id in works.txt:  Author | Title | id=1234")
    return 0


def short_author(field: str) -> str:
    """'Mann, Thomas, 1875-1955' -> 'Mann, Thomas'. Life dates add nothing."""
    parts = [p.strip() for p in field.split(";")]
    out = []
    for p in parts:
        out.append(re.sub(r",\s*\d{3,4}\??-\d{0,4}\??\s*$", "", p))
    return "; ".join(out)


def reclean(out_dir: Path) -> int:
    """Re-run the stripping rules over the kept raw text. No network.

    For iterating on strip_boilerplate: the raw copies do not change, only
    the rules do, so there is no reason to download anything again.
    """
    raw_dir = out_dir / "raw"
    raws = sorted(raw_dir.glob("*.txt"))
    if not raws:
        raise FatalError(
            f"no raw text in {raw_dir}\n\n"
            f"Raw copies are kept from a build. Run one first:\n"
            f"    fetch_corpus.py works.txt {out_dir}")

    ids = {name: (gid, title)
           for name, _, gid, title in parse_manifest(out_dir / "manifest.md")}

    count = len(raws)
    digits = len(str(count))
    print(f"{count} raw works in {raw_dir}\n")

    rows, failed = [], []
    for i, path in enumerate(raws, 1):
        name = path.stem
        head = f"[{i:>{digits}}/{count}] {name}"
        try:
            text = strip_boilerplate(path.read_text(encoding="utf-8",
                                                    errors="replace"))
            (out_dir / f"{name}.txt").write_text(text, encoding="utf-8")
            n = len(text.encode("utf-8"))
            gid, title = ids.get(name, (0, name))
            rows.append((name, n, gid, title))
            status(f"{head} - {size(n)}", final=True)
        except Exception as exc:                      # noqa: BLE001
            failed.append((name, str(exc)))
            status(f"{head} - ERROR: {exc}", final=True)

    write_manifest(out_dir / "manifest.md", rows, "recleaned raw text")
    report(rows, count, failed, 0.0, out_dir)
    return 1 if failed else 0


def report(rows, count, failed, elapsed, out_dir) -> None:
    total = sum(b for _, b, _, _ in rows)
    print(f"\n{len(rows)}/{count} works, {total/1024/1024:.2f} MB, "
          f"{elapsed:.0f}s -> {out_dir}")
    if failed:
        print(f"\n{len(failed)} failed:")
        for label, why in failed:
            print(f"  {label}: {why}")
        print("\nAdd the id by hand:  Author | Title | id=1234")


# --- driver -----------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(
        description="Fetch the pllm corpus from Project Gutenberg.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="  fetch_corpus.py works.txt data/corpus/\n"
               "  fetch_corpus.py --from-manifest data/corpus/\n"
               "  fetch_corpus.py --reclean data/corpus/\n"
               "  fetch_corpus.py --author Grimm data/corpus/\n"
               "  fetch_corpus.py --search Kafka data/corpus/",
    )
    ap.add_argument("--from-manifest", action="store_true",
                    help="re-download the ids in <out_dir>/manifest.md "
                         "instead of resolving works.txt; needs no catalogue")
    ap.add_argument("--reclean", action="store_true",
                    help="re-apply the stripping rules to the raw text "
                         "kept from an earlier build; touches no network")
    ap.add_argument("--author", metavar="NAME",
                    help="list every German work by an author, with ids; "
                         "matches the author field only")
    ap.add_argument("--search", metavar="WORD",
                    help="list catalogue entries matching WORD and exit, to "
                         "find the id of a work the resolver missed")
    ap.add_argument("paths", nargs="+", metavar="PATH",
                    help="works.txt and the output directory, or just the "
                         "output directory with --from-manifest or --search")
    args = ap.parse_args()

    try:
        if args.search:
            if len(args.paths) != 1:
                ap.error("--search takes the output directory only")
            return search(Path(args.paths[0]), args.search)

        if args.author:
            if len(args.paths) != 1:
                ap.error("--author takes the output directory only")
            return search(Path(args.paths[0]), args.author, author_only=True)

        if args.reclean:
            if len(args.paths) != 1:
                ap.error("--reclean takes the output directory only")
            return reclean(Path(args.paths[0]))

        if args.from_manifest:
            if len(args.paths) != 1:
                ap.error("--from-manifest takes the output directory only")
            out_dir = Path(args.paths[0])
            out_dir.mkdir(parents=True, exist_ok=True)
            return rebuild(out_dir)

        if len(args.paths) != 2:
            ap.error("give works.txt and the output directory")
        works_file, out_dir = Path(args.paths[0]), Path(args.paths[1])
        out_dir.mkdir(parents=True, exist_ok=True)
        return build(works_file, out_dir)

    except FatalError as exc:
        print(f"\n{exc}\n", file=sys.stderr)
        return 3


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        sys.exit(130)
