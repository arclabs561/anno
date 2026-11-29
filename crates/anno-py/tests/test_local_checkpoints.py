"""Exercise installed anno_py wheels against explicitly supplied local checkpoints."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import anno_py
import pytest

CASES = [
    (
        "bert",
        "ANNO_PY_TEST_BERT_DIR",
        "onnx",
        "🌍 Angela Merkel visited Berlin.",
        {},
        {"Berlin"},
    ),
    (
        "gliner",
        "ANNO_PY_TEST_GLINER_EDGE",
        "onnx",
        "Élodie: Email john.smith@acme.com or call +1 415 555 0199.",
        {"labels": ["email address", "phone number"], "threshold": 0.3},
        {"john.smith@acme.com", "+1 415 555 0199"},
    ),
    (
        "adaptner",
        "ADAPTNER_MODEL_DIR",
        "onnx",
        "خارطة فلسطين تبين طرق التهجير التي سلكها الفلسطينيون أثناء حرب 1948 ( النكبة ) .",
        {},
        {"1948"},
    ),
    (
        "gliner2-pii",
        "GLINER2_PII_MODEL_DIR",
        "fastino",
        "Élodie: Email john.smith@acme.com or call +1 415 555 0199.",
        {"labels": ["email"]},
        {"john.smith@acme.com"},
    ),
    (
        "glinerel-72m",
        "ANNO_GLINEREL_MODEL_DIR",
        None,
        "🙂 Ada Lovelace was born in London.",
        {},
        {"Ada Lovelace", "London"},
    ),
    (
        "kniv",
        "KNIV_MODEL_DIR",
        None,
        "🙂 Ada Lovelace was born in London.",
        {},
        {"Ada Lovelace", "London"},
    ),
    (
        "otter-cross",
        "OTTER_CROSS_MODEL_DIR",
        None,
        "🙂 Angela Merkel besuchte Berlin.",
        {"labels": ["person", "location"]},
        {"Angela Merkel"},
    ),
    (
        "otter-bi",
        "OTTER_BI_MODEL_DIR",
        None,
        "🙂 Angela Merkel besuchte Berlin.",
        {"labels": ["person", "location"]},
        {"Angela Merkel"},
    ),
]


@pytest.mark.parametrize(
    ("backend", "model_env", "feature", "text", "options", "expected"),
    CASES,
    ids=[case[0] for case in CASES],
)
def test_local_checkpoint(
    backend, model_env, feature, text, options, expected, monkeypatch, tmp_path
):
    if os.environ.get("ANNO_PY_TEST_MODELS") != "1":
        pytest.skip("set ANNO_PY_TEST_MODELS=1 for local checkpoint tests")
    if feature and not getattr(anno_py, f"__{feature}_enabled__"):
        pytest.skip(f"wheel lacks the {feature} feature")
    model = os.environ.get(model_env)
    if not model:
        pytest.skip(f"set {model_env} to the prepared checkpoint")
    monkeypatch.setenv("ANNO_NO_DOWNLOADS", "1")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    if backend == "gliner":
        # An explicit Hub ID must also take precedence over a local default.
        monkeypatch.setenv("GLINER_MODEL_DIR", str(tmp_path / "missing"))
    else:
        model = Path(model).resolve()
    if backend in {"bert", "gliner2-pii"}:
        monkeypatch.setenv("HF_HOME", str(tmp_path))
        monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    if backend == "bert":
        # An explicit path takes priority even when the configured default is invalid.
        monkeypatch.setenv("BERT_ONNX_MODEL_PATH", str(tmp_path / "missing"))

    extractor = anno_py.Extractor(backend=backend, model=model, **options)
    first = extractor.extract(text)
    repeated = extractor.extract(text)
    del extractor  # Release the resident worker before the CLI loads the checkpoint.
    for entities in (first, repeated):
        surfaces = {entity.text for entity in entities}
        assert expected <= surfaces
        if backend == "gliner2-pii":
            assert surfaces == expected
        assert all(text[e.start : e.end] == e.text for e in entities)
    if backend == "bert":
        monkeypatch.setenv("BERT_ONNX_MODEL_PATH", str(model))
        configured = anno_py.Extractor(backend="bert").extract(text)
        assert [(e.text, e.label, e.start, e.end) for e in configured] == [
            (e.text, e.label, e.start, e.end) for e in first
        ]
        with pytest.raises(RuntimeError, match="missing"):
            anno_py.Extractor(backend="bert", model=tmp_path / "missing")
    if backend == "gliner2-pii":
        generic = anno_py.FastinoExtractor(model=model).extract(text, **options)
        assert {e.text for e in generic} == expected
        assert all(text[e.start : e.end] == e.text for e in generic)
    cli = os.environ.get("ANNO_PY_TEST_CLI")
    if cli and feature is None:
        args = [cli, "extract", "--model", backend, "--format", "json", "--text", text]
        if "labels" in options:
            args.extend(["--extract-types", ",".join(options["labels"])])
        result = json.loads(subprocess.check_output(args, timeout=300))
        assert result["provenance"]["runtime_model"] == backend
        rust = sorted(
            (e["type"], e["start"], e["end"], e["text"]) for e in result["entities"]
        )
        assert rust == sorted((e.label, e.start, e.end, e.text) for e in first)
    assert [(e.label, e.start, e.end) for e in first] == [
        (e.label, e.start, e.end) for e in repeated
    ]


def test_local_gliner_v1_directory(monkeypatch, tmp_path):
    """Replay the pinned GLiNER v1 span export also used by the stacked NuNER test."""
    if os.environ.get("ANNO_PY_TEST_MODELS") != "1" or not anno_py.__onnx_enabled__:
        pytest.skip("requires an ONNX wheel and ANNO_PY_TEST_MODELS=1")
    model = os.environ.get("ANNO_PY_TEST_GLINER_V1_DIR")
    if not model:
        pytest.skip("set ANNO_PY_TEST_GLINER_V1_DIR to the prepared NuNerZero_onnx snapshot")
    model = Path(model).resolve()
    monkeypatch.setenv("ANNO_NO_DOWNLOADS", "1")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    text = "📍 Alice visited Paris."
    expected = [("LOC", "Paris", 16, 21), ("PER", "Alice", 2, 7)]
    for configured, kwargs in [(tmp_path / "missing", {"model": model}), (model, {})]:
        monkeypatch.setenv("GLINER_MODEL_DIR", str(configured))
        extractor = anno_py.Extractor(backend="gliner", labels=["person", "location"], **kwargs)
        entities = extractor.extract(text)
        del extractor
        assert sorted((e.label, e.text, e.start, e.end) for e in entities) == expected
        assert all(text[e.start : e.end] == e.text for e in entities)

    cli = os.environ.get("ANNO_PY_TEST_CLI")
    if cli:
        args = [
            cli, "extract", "--model", "gliner", "--extract-types", "person,location",
            "--format", "json", "--text", text,
        ]
        result = json.loads(subprocess.check_output(args, timeout=300))
        assert result["provenance"]["runtime_model"] == "GLiNER-ONNX"
        assert Path(result["provenance"]["checkpoint"]) == model
        cli_spans = sorted((e["type"], e["text"], e["start"], e["end"]) for e in result["entities"])
        assert cli_spans == expected


@pytest.mark.skipif(not anno_py.__onnx_enabled__, reason="requires an ONNX wheel")
def test_local_gliner_poly_directory(monkeypatch, tmp_path):
    fixtures = Path(__file__).resolve().parents[2] / "anno/tests/bughunt7_data"
    model = tmp_path / "split"
    shutil.copytree(fixtures / "gliner_poly_split", model)
    tokenizer = fixtures / "hf_home/hub/models--bh7--gliner-span/snapshots/fixture/tokenizer.json"
    for name in ["tokenizer.json", "label_tokenizer.json"]:
        shutil.copyfile(tokenizer, model / name)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("ANNO_NO_DOWNLOADS", "1")
    monkeypatch.setenv("GLINER_POLY_MODEL_PATH", str(tmp_path / "absent"))
    text = "À John   Smith!"
    extractor = anno_py.Extractor(backend="gliner-poly", model=model, labels=["location", "person"])
    expected = [("PER", "John   Smith", 2, 14)]
    for _ in range(2):
        row = extractor.extract(text)
        assert [(e.label, e.text, e.start, e.end) for e in row] == expected
    monkeypatch.setenv("GLINER_POLY_MODEL_PATH", str(model))
    assert anno_py.Extractor(backend="gliner-poly", labels=["location"]).extract(text) == []
