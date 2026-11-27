"""FR-0025: the guarded schema-discovery memory check that ships in the team image."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from cognee.tasks.graph.gliner_demo import memory_check
from cognee.tasks.graph.gliner_demo.schema import MAX_SKETCH_WORDS


class _Schema:
    def entities(self, _labels):
        return self

    def relations(self, _labels):
        return self


class _Extractor:
    """Stands in for gliner2's extractor; records the text the probe sent."""

    def __init__(self, max_len=4096, result=None):
        self.config = SimpleNamespace(max_len=max_len)
        self.texts: list[str] = []
        self._result = result if result is not None else {}

    def create_schema(self):
        return _Schema()

    def extract(self, text, _schema, **_kwargs):
        self.texts.append(text)
        return self._result


def test_probe_uses_the_same_sketch_cap_as_schema_preparation():
    extractor = _Extractor(max_len=4096)

    result = memory_check.probe_document(
        extractor, memory_check.synthetic_worst_case_document(), "doc"
    )

    assert result.sketch_words <= MAX_SKETCH_WORDS
    assert len(extractor.texts) == 1
    assert len(extractor.texts[0].split()) <= MAX_SKETCH_WORDS


def test_probe_honours_a_smaller_model_window():
    extractor = _Extractor(max_len=50)

    result = memory_check.probe_document(extractor, "word " * 500, "doc")

    assert result.sketch_words <= 50


def test_probe_reports_fired_labels_without_the_document_text():
    result_payload = {"entities": {"person": ["Tim Cook"]}}
    extractor = _Extractor(result=result_payload)

    result = memory_check.probe_document(extractor, "Tim Cook runs Apple. " * 20, "doc")
    line = memory_check.format_result(result)

    assert result.entity_types == ["person"]
    assert "Tim Cook" not in line
    assert "entity_types=['person']" in line


def test_main_passes_on_a_cheap_probe(monkeypatch, capsys):
    monkeypatch.setattr(
        "cognee.tasks.graph.gliner_demo.extractor.load_extractor", lambda *a, **k: _Extractor()
    )

    code = memory_check.main(["--limit-gib", "64", "--max-growth-gib", "64"])

    out = capsys.readouterr().out
    assert code == 0
    assert "RESULT: OK" in out
    assert "synthetic-worst-case" in out


def test_main_fails_when_growth_exceeds_the_limit(monkeypatch, capsys):
    monkeypatch.setattr(
        "cognee.tasks.graph.gliner_demo.extractor.load_extractor", lambda *a, **k: _Extractor()
    )
    monkeypatch.setattr(
        memory_check,
        "probe_document",
        lambda *a, **k: memory_check.ProbeResult(
            name="big",
            document_bytes=1,
            sketch_words=1,
            seconds=0.1,
            growth_bytes=3 * 1024**3,
            peak_bytes=5 * 1024**3,
        ),
    )

    code = memory_check.main(["--limit-gib", "64", "--max-growth-gib", "2"])

    out = capsys.readouterr().out
    assert code == 1
    assert "FAIL synthetic-worst-case" in out
    assert "limit 2.0GiB" in out
    assert "RESULT: FAIL" in out


def test_main_reads_files_and_rejects_missing_ones(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        "cognee.tasks.graph.gliner_demo.extractor.load_extractor", lambda *a, **k: _Extractor()
    )
    doc = tmp_path / "readme.txt"
    doc.write_text("Acme Corp opened an office in Berlin. " * 40, encoding="utf-8")

    assert memory_check.main([str(doc), "--limit-gib", "64", "--max-growth-gib", "64"]) == 0
    assert "readme.txt:" in capsys.readouterr().out

    assert memory_check.main([str(tmp_path / "missing.txt")]) == 2


@pytest.mark.parametrize("bad", [["--limit-gib", "0"], ["--max-growth-gib", "-1"]])
def test_main_rejects_non_positive_limits(bad):
    assert memory_check.main(bad) == 2


def test_current_rss_is_positive():
    assert memory_check.current_rss_bytes() > 0
