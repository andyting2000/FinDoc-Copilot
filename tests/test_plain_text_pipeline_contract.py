from pathlib import Path

from app.services import embedding_service


APP_ROOT = Path("app")


def test_app_has_no_structured_pdf_converter_runtime_references():
    forbidden = [
        "doc" + "ling",
        "Hybrid" + "Chunker",
        "Document" + "Converter",
        "Pdf" + "PipelineOptions",
    ]
    app_text = _combined_text(APP_ROOT)

    for pattern in forbidden:
        assert pattern.casefold() not in app_text.casefold()


def test_app_has_no_local_tokenizer_or_model_loading_references():
    forbidden = [
        "Auto" + "Tokenizer",
        "Auto" + "Model",
        "Auto" + "ModelForCausalLM",
        "Sentence" + "Transformer",
        "from_" + "pretrained",
        "embedding_" + "token_" + "budget",
    ]
    app_text = _combined_text(APP_ROOT)
    requirements = Path("requirements.txt").read_text(encoding="utf-8")

    for pattern in forbidden:
        assert pattern not in app_text
    assert "trans" + "formers" not in requirements


def test_plain_embedding_path_does_not_require_pytorch():
    app_text = _combined_text(APP_ROOT)
    requirements = Path("requirements.txt").read_text(encoding="utf-8")

    assert "torch" not in app_text.casefold()
    assert "torch" not in requirements.casefold()


def test_active_pdf_parser_does_not_depend_on_pymupdf():
    app_text = _combined_text(APP_ROOT)
    requirements = Path("requirements.txt").read_text(encoding="utf-8")

    assert "import fitz" not in app_text
    assert "pymupdf" not in requirements.casefold()


def test_remote_embedding_receives_plain_chunk_text(monkeypatch):
    captured = []

    class FakeClient:
        def embed_texts(self, texts):
            captured.extend(texts)
            return [[0.01] * 4096 for _text in texts]

    monkeypatch.setattr("app.core.config.settings.E2E_TEST_MODE", False)
    monkeypatch.setattr(embedding_service, "_client", FakeClient())

    text = "Revenue was $10 million."

    embedding_service.embed_batch([text])

    assert captured == [text]


def _combined_text(root: Path) -> str:
    return "\n".join(
        path.read_text(encoding="utf-8")
        for path in root.rglob("*.py")
        if "__pycache__" not in path.parts
    )
