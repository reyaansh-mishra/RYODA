#!/usr/bin/env python3
"""Manually build a SPLIT + CACHED index of `extra_info/` Markdown. (Run by hand.)

Why: the AI shouldn't have to read every `.md` source file to find one fact. This
scans `extra_info/**/*.md`, splits each file into small, heading-aware chunks using
the SAME chunker RYODA uses at runtime (`ryoda.extra_info.chunk_markdown`), and
writes a cache:

    <out>/index.json          # manifest + per-chunk keywords + source signature
    <out>/chunks/NNNNNN.md    # one file per chunk (the exact slice of source)

Default out dir is `<extra_info>/.cache`. RYODA's `ExtraInfoStore` automatically
prefers this cache when it is present and provably in sync with the source `.md`
(matching (mtime,size) signature + same chunk size); otherwise it re-reads source.

Find the EXACT thing (retrieval self-test / shell use):

    python3 mac/scripts/split_extra_info.py --query "what happens to my kidney?"

Retrieval mode for the assistant (per-query exact chunks; note KV-cache tradeoff
documented in mac/ryoda/extra_info.py):

    export RYODA_EXTRA_INFO_MODE=auto        # instead of `stable`

USAGE
    python3 mac/scripts/split_extra_info.py [--dir DIR] [--out OUT]
        [--chunk-chars N] [--overlap N] [--query Q] [--clean] [--k K]

DIR defaults to `RYODA_EXTRA_INFO_DIR` or `mac/extra_info`. Re-run any time after
editing/adding `.md`. NOTHING is sent anywhere; fully local.
"""
import argparse
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

MAC_DIR = Path(__file__).resolve().parents[1]
if str(MAC_DIR) not in sys.path:
    sys.path.insert(0, str(MAC_DIR))

from ryoda import settings  # noqa: E402
from ryoda.extra_info import (  # noqa: E402
    CACHE_DIRNAME, CACHE_VERSION, ExtraInfoStore, MDChunk,
    _first_title, _norm, _tokens, chunk_markdown,
)

_SKIP_DIRS = {CACHE_DIRNAME, "__pycache__", ".git"}
_TOKEN_FILE_RE = re.compile(r"[^a-zA-Z0-9._-]+")


def default_source_dir() -> Path:
    raw = os.environ.get("RYODA_EXTRA_INFO_DIR")
    return Path(raw).expanduser().resolve() if raw else (MAC_DIR / "extra_info")


def iter_markdown(root: Path):
    root = Path(root)
    if not root.is_dir():
        return
    for p in sorted(root.rglob("*.md")):
        if not p.is_file():
            continue
        if any(part in _SKIP_DIRS for part in p.parts):
            continue
        if CACHE_DIRNAME in p.parts:
            continue
        name = p.name.lower()
        if name == ".ds_store" or name.endswith(".md.tmp"):
            continue
        yield p


def _keywords(chunk: MDChunk):
    stem = Path(chunk.file).stem.replace("_", " ").replace("-", " ")
    toks = set()
    for s in (chunk.text, chunk.heading, chunk.title, stem, chunk.file):
        toks |= _tokens(s or "")
    return sorted(toks)


def build(source_dir: Path, out_dir: Path, max_chars: int, overlap: int, clean: bool):
    source_dir = source_dir.resolve()
    out_dir = out_dir.resolve()
    chunks_dir = out_dir / "chunks"

    if clean and out_dir.exists():
        shutil.rmtree(out_dir)
    chunks_dir.mkdir(parents=True, exist_ok=True)
    # remove stale chunk files from a previous build
    for old in chunks_dir.glob("*"):
        if old.is_file():
            old.unlink()

    files_meta = []
    chunks_out = []
    source_sig = []   # [rel_path, mtime, size] for staleness check at runtime

    for path in iter_markdown(source_dir):
        try:
            st = path.stat()
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        rel = str(path.relative_to(source_dir))
        title = _first_title(text) or path.stem
        mtime, size = float(st.st_mtime), int(st.st_size)
        source_sig.append([rel, mtime, size])

        md_chunks = chunk_markdown(
            text, file=rel, title=title, abspath=str(path),
            mtime=mtime, size=size, max_chars=max_chars, overlap=overlap,
        )

        per_file = []
        for ch in md_chunks:
            cid = f"{len(chunks_out):06d}"
            # one exact slice per chunk; `.md` for human reading. Under `.cache`, never re-scanned.
            safe = _TOKEN_FILE_RE.sub("_", rel).strip("_") or "file"
            chunk_name = f"{cid}__{safe}.md"
            chunk_rel = f"chunks/{chunk_name}"
            header = f"### SOURCE: {rel}" + (f" › {ch.heading}" if ch.heading else "") + "\n"
            (chunks_dir / chunk_name).write_text(header + ch.text.strip() + "\n", encoding="utf-8")

            chunks_out.append({
                "id": cid,
                "file": rel,
                "title": ch.title,
                "heading": ch.heading,
                "text": ch.text,
                "keywords": _keywords(ch),
                "norm": _norm(" ".join([ch.file, ch.title, ch.heading, ch.text])),
                "path": chunk_rel,
                "chars": len(ch.text),
                "mtime": mtime,
                "size": size,
            })
            per_file.append(cid)

        files_meta.append({
            "file": rel, "title": title, "mtime": mtime, "size": size, "chunks": len(per_file),
        })

    source_sig.sort(key=lambda r: r[0])
    index = {
        "version": CACHE_VERSION,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "source_dir": str(source_dir),
        "out_dir": str(out_dir),
        "chunk_chars": max_chars,
        "overlap": overlap,
        "source_sig": source_sig,
        "files": files_meta,
        "chunks": chunks_out,
    }
    (out_dir / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    return index


def query_cache(source_dir: Path, query: str, k: int):
    """Show the EXACT chunks RYODA would retrieve for `query`. Reads via ExtraInfoStore."""
    store = ExtraInfoStore(directory=str(source_dir))
    store.refresh()
    selected = store.search(query, k=k)
    if not selected:
        print("(no matching chunks)")
        return
    for ch in selected:
        print("=" * 60)
        src = f"### SOURCE: {ch.file}" + (f" › {ch.heading}" if ch.heading else "")
        print(src)
        print(ch.text.strip())


def main(argv=None):
    p = argparse.ArgumentParser(description="Split + cache extra_info/*.md for exact retrieval.")
    p.add_argument("--dir", default=None, help="source extra_info dir (default RYODA_EXTRA_INFO_DIR or mac/extra_info)")
    p.add_argument("--out", default=None, help="cache output dir (default <dir>/.cache)")
    p.add_argument("--chunk-chars", type=int, default=int(settings.EXTRA_INFO_CHUNK_CHARS),
                   help="max chars per chunk (default RYODA EXTRA_INFO_CHUNK_CHARS / 1600); must match runtime")
    p.add_argument("--overlap", type=int, default=120, help="overlap chars for hard splits (default 120)")
    p.add_argument("--clean", action="store_true", help="remove existing cache dir first")
    p.add_argument("--query", default=None, help="after building, print exact chunks matching this query")
    p.add_argument("--k", type=int, default=int(settings.EXTRA_INFO_TOP_K), help="chunks to show for --query")
    args = p.parse_args(argv)

    source_dir = Path(args.dir).expanduser().resolve() if args.dir else default_source_dir()
    out_dir = Path(args.out).expanduser().resolve() if args.out else (source_dir / CACHE_DIRNAME)
    max_chars = max(1, int(args.chunk_chars))

    if not source_dir.is_dir():
        print(f"[split] source dir not found: {source_dir}", file=sys.stderr)
        return 2

    index = build(source_dir, out_dir, max_chars, max(0, int(args.overlap)), args.clean)

    n_files = len(index["files"])
    n_chunks = len(index["chunks"])
    print(f"[split] scanned {n_files} .md file(s) in {source_dir}")
    print(f"[split] wrote {n_chunks} chunk(s) + index.json -> {out_dir}")
    print(f"[split] chunk_chars={index['chunk_chars']} overlap={index['overlap']} "
          f"chunks_dir={out_dir / 'chunks'}")
    print("[split] RYODA auto-uses this cache when in sync. Re-run after editing .md.")
    print("[split] exact retrieval: RYODA_EXTRA_INFO_MODE=auto  (see docstring).")

    if args.query:
        print()
        print(f"[split] query: {args.query!r}  (top {args.k})")
        query_cache(source_dir, args.query, max(1, int(args.k)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
