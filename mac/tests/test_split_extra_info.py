"""Tests for mac/scripts/split_extra_info.py + ExtraInfoStore disk-cache loading."""
import importlib.util
import json
from pathlib import Path

import pytest

MAC_DIR = Path(__file__).resolve().parents[1]
SCRIPT = MAC_DIR / "scripts" / "split_extra_info.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("split_extra_info", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_warmup_timeout_defaults_to_ollama_timeout():
    from ryoda import settings
    # Regression: a 4s warmup budget abandoned prefill -> first real turn re-prefilled (slow TTFT).
    assert settings.OLLAMA_WARMUP_TIMEOUT == settings.OLLAMA_TIMEOUT


def test_split_builds_cache_and_exact_retrieval(tmp_path):
    split = _load_script()
    src = tmp_path / "extra_info"
    src.mkdir()
    (src / "KIDNEYS.md").write_text(
        "# Kidneys\n\n## Donating one kidney\nYou can live with one kidney; "
        "the remaining kidney compensates.\n\n## Other\nUnrelated text about yoga.\n",
        encoding="utf-8",
    )
    out = src / ".cache"
    index = split.build(src, out, max_chars=1600, overlap=120, clean=True)

    # cache artifacts
    assert (out / "index.json").is_file()
    assert index["chunks"], "expected at least one chunk"
    assert any((out / c["path"]).is_file() for c in index["chunks"])
    kidney = next(c for c in index["chunks"] if "compensates" in c["text"])
    assert kidney["file"] == "KIDNEYS.md"
    assert "kidney" in kidney["keywords"] or "kidneys" in kidney["keywords"]
    assert any(k.startswith("donat") for k in kidney["keywords"]) or "donating" in kidney["keywords"]

    # ExtraInfoStore auto-uses the in-sync disk cache...
    from ryoda.extra_info import ExtraInfoStore
    store = ExtraInfoStore(directory=str(src))
    store.refresh()
    # ...and .cache chunk .md files are NOT re-scanned as sources
    assert all(".cache" not in Path(f["file"]).parts for f in store.files())
    assert len(store.all_chunks()) == len(index["chunks"])

    # exact retrieval finds just the relevant slice
    hits = store.search("can I live with one kidney donating", k=1)
    assert hits and "compensates" in hits[0].text


def test_stale_cache_falls_back_to_live_scan(tmp_path):
    split = _load_script()
    src = tmp_path / "extra_info"
    src.mkdir()
    md = src / "FACTS.md"
    md.write_text("# Facts\n\nOriginal fact about eyes.\n", encoding="utf-8")
    split.build(src, src / ".cache", max_chars=1600, overlap=120, clean=True)

    # edit the source AFTER building the cache -> signature mismatch
    md.write_text("# Facts\n\nChanged fact about LIVERS now.\n", encoding="utf-8")

    from ryoda.extra_info import ExtraInfoStore
    store = ExtraInfoStore(directory=str(src))
    store.refresh()
    texts = " ".join(c.text for c in store.all_chunks())
    assert "LIVERS" in texts and "Original fact about eyes" not in texts


def test_missing_cache_uses_live_scan(tmp_path):
    src = tmp_path / "extra_info"
    src.mkdir()
    (src / "X.md").write_text("# X\n\nhello world\n", encoding="utf-8")
    from ryoda.extra_info import ExtraInfoStore
    store = ExtraInfoStore(directory=str(src))   # no .cache built
    store.refresh()
    assert any("hello world" in c.text for c in store.all_chunks())


def test_script_main_end_to_end(tmp_path, capsys):
    split = _load_script()
    src = tmp_path / "extra_info"
    src.mkdir()
    (src / "A.md").write_text("# A\n\nalpha beta gamma\n", encoding="utf-8")
    rc = split.main(["--dir", str(src), "--query", "alpha"])
    assert rc == 0
    assert (src / ".cache" / "index.json").is_file()
    out = capsys.readouterr().out
    assert "wrote" in out and "alpha" in out


def test_cache_chunk_size_mismatch_falls_back(tmp_path):
    split = _load_script()
    src = tmp_path / "extra_info"
    src.mkdir()
    (src / "B.md").write_text("# B\n\n" + ("word " * 500), encoding="utf-8")
    split.build(src, src / ".cache", max_chars=1600, overlap=120, clean=True)

    from ryoda.extra_info import ExtraInfoStore
    # runtime chunk size differs from cache chunk_chars -> must NOT load stale cache
    store = ExtraInfoStore(directory=str(src), max_chars=400)
    store.refresh()
    assert len(store.all_chunks()) > len(json.loads((src / ".cache" / "index.json").read_text())["chunks"])
