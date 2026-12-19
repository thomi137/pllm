#!/usr/bin/env python3
"""Check a fetched corpus before anything is trained on it.

    python3 check_corpus.py data/corpus/

Prints a Markdown report and exits non-zero if any hard check fails.

Hard failures make the corpus unusable and must be fixed:

  boilerplate   Gutenberg header, footer or transcriber's notes left in the
                text. This is the Leipzig lesson in a new costume: text the
                tokenizer was never meant to see becomes a frequent pattern,
                and the loss improves for the wrong reason.
  tabs          A tab in the text. The Leipzig corpus hid sentence ids behind
                one, and the bug took a day to find because the separator is
                invisible.
  replacement   U+FFFD, the replacement character. The fetcher decodes with
                errors="replace", so one of these means a byte sequence was
                not valid UTF-8 and the text is damaged.
  control       Any other control character.
  unlisted      A .txt file that the manifest does not record, so its
                provenance is unknown.

Warnings are judgement calls and are reported, not enforced:

  orthography   Pre-1901 spelling, counted as unambiguous old forms: Thür,
                Theil, giebt, seyn and the like. A bare 'th' count will not
                do, because modern German has Theater and Thema; these forms
                have no modern reading. Mixing two orthographies makes the
                tokenizer spend merges on both spellings of the same word.
  verse         A work whose lines are mostly short is a poetry collection,
                which distorts the token statistics.
"""

import re
from collections import Counter
import statistics
import sys
import unicodedata
from pathlib import Path

# Anything that betrays Gutenberg's wrapper surviving into the text.
BOILERPLATE = [
    (re.compile(r"PROJECT GUTENBERG", re.IGNORECASE), "Project Gutenberg"),
    (re.compile(r"gutenberg\.(org|net)", re.IGNORECASE), "gutenberg.org"),
    (re.compile(r"\*\*\*\s*(START|END) OF", re.IGNORECASE), "*** marker"),
    (re.compile(r"Transcriber'?s? Note", re.IGNORECASE), "transcriber's note"),
    (re.compile(r"Anmerkungen zur Transkription", re.IGNORECASE),
     "Anmerkungen zur Transkription"),
    (re.compile(r"\betext\b", re.IGNORECASE), "etext"),
]

# Spellings abolished by the 1901 orthographic conference that have no
# modern reading. Deliberately not a plain 'th' count: Theater, Thema and
# Thron are current German and would drown the signal.
OLD_FORMS = re.compile(
    r"\b("
    r"[Tt]h(?:ür|or|ür[el]|al|äler|eil|ier|at|urm|ron[e]?s)\w*"
    r"|[Tt]hun|[Tt]hut|[Gg]iebt|[Ss]eyn|[Ss]ey"
    r"|[Mm]uth\w*|[Nn]oth\w*|[Ww]erth\w*|[Nn]öthig\w*|[Rr]oth\w*"
    r"|\w*thümlich\w*"
    r")\b"
)
RE_ROW = re.compile(r"^\|\s*([^|]+?)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(.*?)\s*\|$")

# Fraktur emphasis carried over as literal characters: "+gesperrt+", "~Antiqua~".
# Harmless to read, but the tokenizer would have to spend merges on it.
RE_MARKUP = re.compile(r"(?<![\w+~])([+~])(?!\1)\w[\w \-]{0,40}\w\1(?![\w+~])")
MARKUP_MIN = 20          # single occurrences are punctuation, not markup

# A novel is never this short. Eleven files were once written out at one byte
# each by a bad stripping rule, and every one of them was reported as ok.
MIN_BYTES = 10_000

SHORT_LINE = 45          # chars; below this a line looks like verse
VERSE_SHARE = 0.60       # share of short lines that makes a work suspect
OLD_PER_10K = 1.0        # old forms per 10k characters that counts as pre-1901
OLD_MIN = 5              # and at least this many, so a quotation is not enough


def manifest_names(path: Path) -> set[str]:
    if not path.exists():
        return set()
    out = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        m = RE_ROW.match(line.strip())
        if m:
            out.add(m[1])
    return out


def control_chars(text: str) -> list[str]:
    """Control characters other than newline, as code point names."""
    bad = {c for c in text if c != "\n" and unicodedata.category(c) == "Cc"}
    return sorted(f"U+{ord(c):04X}" for c in bad)


def inspect(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    lines = [ln for ln in text.splitlines() if ln.strip()]

    found = [label for rx, label in BOILERPLATE if rx.search(text)]
    short = sum(1 for ln in lines if len(ln) < SHORT_LINE)

    old = Counter(m.group(0) for m in OLD_FORMS.finditer(text))
    n_old = sum(old.values())
    markup = Counter(m[1] for m in RE_MARKUP.finditer(text))

    return {
        "name": path.stem,
        "bytes": len(text.encode("utf-8")),
        "chars": len(text),
        "lines": len(lines),
        "boilerplate": found,
        "tabs": text.count("\t"),
        "replacement": text.count("\ufffd"),
        "control": control_chars(text),
        "old_forms": old,
        "old_n": n_old,
        "markup": markup,
        "markup_n": sum(markup.values()),
        "old_per_10k": 10_000 * n_old / max(len(text), 1),
        "verse_share": short / max(len(lines), 1),
        "median_line": statistics.median(len(ln) for ln in lines) if lines else 0,
    }


def is_old(r: dict) -> bool:
    return r["old_n"] >= OLD_MIN and r["old_per_10k"] >= OLD_PER_10K


def table(rows: list[dict]) -> str:
    head = ("Datei", "Bytes", "Zeilen", "Median", "alt/10k", "Kurz", "Status")
    cells = [head]
    for r in rows:
        flags = []
        if r["boilerplate"]:
            flags.append("BOILERPLATE")
        if r["tabs"]:
            flags.append(f"{r['tabs']} TABS")
        if r["replacement"]:
            flags.append(f"{r['replacement']} U+FFFD")
        if r["control"]:
            flags.append("CONTROL")
        if r["bytes"] < MIN_BYTES:
            flags.append("TOO SHORT")
        if not r["in_manifest"]:
            flags.append("UNLISTED")
        if is_old(r):
            flags.append("pre-1901?")
        if r["verse_share"] > VERSE_SHARE:
            flags.append("verse?")
        if r["markup_n"] >= MARKUP_MIN:
            flags.append("markup?")
        cells.append((
            r["name"],
            str(r["bytes"]),
            str(r["lines"]),
            str(int(r["median_line"])),
            f"{r['old_per_10k']:.1f}",
            f"{100*r['verse_share']:.0f}%",
            ", ".join(flags) or "ok",
        ))

    width = [max(len(row[i]) for row in cells) for i in range(len(head))]
    left = {0, 6}

    def line(row):
        return "| " + " | ".join(
            row[i].ljust(width[i]) if i in left else row[i].rjust(width[i])
            for i in range(len(head))
        ) + " |"

    sep = "|" + "|".join(
        (":" + "-" * (width[i] + 1) if i in left else "-" * (width[i] + 1) + ":")
        for i in range(len(head))
    ) + "|"

    return "\n".join([line(head), sep, *(line(c) for c in cells[1:])])


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2

    corpus = Path(sys.argv[1])
    files = sorted(corpus.glob("*.txt"))
    if not files:
        print(f"no .txt files in {corpus}", file=sys.stderr)
        return 2

    listed = manifest_names(corpus / "manifest.md")
    rows = []
    for path in files:
        r = inspect(path)
        r["in_manifest"] = (not listed) or (r["name"] in listed)
        rows.append(r)

    total = sum(r["bytes"] for r in rows)
    print("# Corpus check\n")
    print(f"{len(rows)} works, {total/1024/1024:.2f} MB, "
          f"{sum(r['lines'] for r in rows)} non-empty lines\n")
    print(table(rows))

    hard = [r for r in rows if r["boilerplate"] or r["tabs"]
            or r["replacement"] or r["control"] or not r["in_manifest"]
            or r["bytes"] < MIN_BYTES]
    warn = [r for r in rows if is_old(r) or r["verse_share"] > VERSE_SHARE
            or r["markup_n"] >= MARKUP_MIN]

    print()
    if hard:
        print(f"## {len(hard)} hard failures\n")
        for r in hard:
            why = []
            if r["boilerplate"]:
                why.append("boilerplate: " + ", ".join(r["boilerplate"]))
            if r["tabs"]:
                why.append(f"{r['tabs']} tab characters")
            if r["replacement"]:
                why.append(f"{r['replacement']} replacement characters")
            if r["control"]:
                why.append("control characters: " + ", ".join(r["control"]))
            if r["bytes"] < MIN_BYTES:
                why.append(f"only {r['bytes']} bytes, so the text itself is "
                           f"missing, not just the boilerplate")
            if not r["in_manifest"]:
                why.append("not recorded in manifest.md")
            print(f"- `{r['name']}` — {'; '.join(why)}")
        print("\nFix these before training. Delete the file and refetch, or "
              "widen the stripping rules in fetch_corpus.py.")

    if warn:
        print(f"\n## {len(warn)} to look at\n")
        for r in warn:
            why = []
            if is_old(r):
                top = ", ".join(f"{w} ({n})"
                                for w, n in r["old_forms"].most_common(6))
                why.append(f"{r['old_n']} pre-1901 forms "
                           f"({r['old_per_10k']:.1f} per 10k): {top}")
            if r["verse_share"] > VERSE_SHARE:
                why.append(f"{100*r['verse_share']:.0f}% of lines are shorter "
                           f"than {SHORT_LINE} characters, so probably verse")
            if r["markup_n"] >= MARKUP_MIN:
                kinds = ", ".join(f"{c}...{c} ({n})"
                                  for c, n in r["markup"].most_common())
                why.append(f"{r['markup_n']} Fraktur emphasis markers: {kinds}")
            print(f"- `{r['name']}` — {'; '.join(why)}")
        print("\nNone of these is automatically wrong. Decide and note the decision.")

    if not hard and not warn:
        print("All checks passed.")

    return 1 if hard else 0


if __name__ == "__main__":
    sys.exit(main())
