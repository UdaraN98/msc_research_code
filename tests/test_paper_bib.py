"""The paper's generated bibliography must match thesis/refs.bib."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("paper_bib", ROOT / "scripts" / "paper_bib.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_paper_citations_resolve_in_master_bib():
    pb = _load()
    entries = pb.split_entries(pb.MASTER.read_text())
    missing = [k for k in pb.cited_keys(pb.PAPER.read_text()) if k not in entries]
    assert missing == []


def test_generated_paper_bib_is_current():
    pb = _load()
    entries = pb.split_entries(pb.MASTER.read_text())
    keys = sorted(pb.cited_keys(pb.PAPER.read_text()))
    body = "\n\n".join(entries[k] for k in keys) + "\n"
    assert pb.OUT.read_text().endswith(body), "re-run scripts/paper_bib.py"


def test_cite_parser_handles_lists_and_options():
    pb = _load()
    tex = r"\citep{a, b} \cite[p.~3]{c} \citet{a}"
    assert pb.cited_keys(tex) == ["a", "b", "c"]
