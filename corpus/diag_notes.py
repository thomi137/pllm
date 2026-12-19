#!/usr/bin/env python3
"""Show what the note stripper decides, and why, for one raw file.

    diag_notes.py data/corpus/raw/theodorfontane-derstechlin.txt

Prints every heading RE_NOTE matches in the raw text, where it sits relative
to the midpoint (which decides head versus tail handling), what
note_block_end() returns for it, and whether the heading survives the full
strip_boilerplate(). Reads the raw copy, so it needs no network and changes
nothing.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import fetch_corpus as fc  # noqa: E402


def show(path: Path) -> int:
    raw = path.read_text(encoding="utf-8", errors="replace")
    print(f"# {path.name}\n")
    print(f"raw: {len(raw)} characters, {raw.count(chr(10))} lines")

    # strip_boilerplate works on the text after the markers, so measure there.
    try:
        after = fc.strip_boilerplate(raw)
    except ValueError as exc:
        print(f"\nstrip_boilerplate raised: {exc}")
        after = None

    body = raw
    m = fc.RE_START.search(body) or fc.RE_START_OLD.search(body)
    if m:
        body = body[m.end():]
        print(f"start marker: {m.group(0)[:60]!r}")
    else:
        print("start marker: NONE FOUND")
    m = fc.RE_END.search(body) or fc.RE_END_OLD.search(body)
    if m:
        body = body[: m.start()]
        print(f"end marker:   {m.group(0)[:60]!r}")
    else:
        print("end marker:   NONE FOUND")

    body = fc.RE_CREDIT.sub("", body, count=1)
    half = len(body) // 2
    print(f"\nbody: {len(body)} characters, midpoint at {half}\n")

    hits = list(fc.RE_NOTE.finditer(body))
    if not hits:
        print("RE_NOTE matches nothing in the body.")
    for i, m in enumerate(hits, 1):
        line = body[:m.start()].count("\n") + 1
        where = "TAIL (truncates)" if m.start() > half else "HEAD (cut block)"
        end = fc.note_block_end(body, m)
        print(f"{i}. line {line}, offset {m.start()} - {where}")
        print(f"   heading: {m.group(0)!r}")
        if m.start() > half:
            print(f"   would truncate {len(body) - m.start()} characters")
        elif end is None:
            print("   note_block_end: None - LEFT ALONE, this is the leftover")
        else:
            print(f"   note_block_end: {end} (cuts {end - m.start()} characters)")
            print(f"   first kept line: {body[end:body.find(chr(10), end)]!r}")
        print()

    # The lines right after each heading, which is what the rules key on.
    for i, m in enumerate(hits, 1):
        print(f"--- context of match {i} " + "-" * 40)
        start = body.rfind("\n", 0, m.start()) + 1
        for ln in body[start:].split("\n")[:8]:
            print(f"   {len(ln) - len(ln.lstrip()):>2} indent | {ln!r}")
        print()

    if after is not None:
        left = "Anmerkungen zur Transkription" in after
        print(f"after strip_boilerplate: {len(after)} characters, "
              f"heading still present: {left}")
    return 0


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    return show(Path(sys.argv[1]))


if __name__ == "__main__":
    raise SystemExit(main())
