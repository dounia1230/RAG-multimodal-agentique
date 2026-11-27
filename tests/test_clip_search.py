"""Retrieval regressions; no downloaded models or running services required."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from llama_index.core.schema import TextNode

import rag


@pytest.fixture
def retrieval(monkeypatch):
    text_store, image_store = Mock(), Mock()
    text_encoder, image_encoder = Mock(), Mock()
    text_encoder.get_query_embedding.return_value = [0.1] * 768
    image_encoder.get_query_embedding.return_value = [0.2] * 512
    monkeypatch.setattr(rag, "stores", lambda: (text_store, image_store))
    monkeypatch.setattr(rag, "text_model", lambda: text_encoder)
    monkeypatch.setattr(rag, "clip_model", lambda: image_encoder)
    return text_store, image_store, text_encoder, image_encoder


def test_direct_clip_search_uses_image_vectors_and_document_filter(retrieval):
    text_store, image_store, text_encoder, image_encoder = retrieval
    figure = TextNode(id_="figure", text="Encoder diagram")
    image_store.query.return_value = SimpleNamespace(nodes=[figure])

    assert rag.search("encoder diagram", "selected-pdf", kind="image_clip") == [figure]

    query = image_store.query.call_args.args[0]
    assert query.query_embedding == [0.2] * 512
    assert {item.key: item.value for item in query.filters.filters} == {
        "pdf_id": "selected-pdf", "kind": "image",
    }
    image_encoder.get_query_embedding.assert_called_once_with("encoder diagram")
    text_encoder.get_query_embedding.assert_not_called()
    text_store.query.assert_not_called()


def test_hybrid_ranking_promotes_agreement_between_clip_and_captions(retrieval):
    text_store, image_store, _, _ = retrieval
    figures = [TextNode(id_=str(i), text=f"Figure {i}") for i in range(4)]
    text_store.query.return_value = SimpleNamespace(nodes=figures[:3])
    image_store.query.return_value = SimpleNamespace(nodes=figures[1:])

    hits = rag.search("diagram", "selected-pdf", kind="image", top_k=3)

    # The top CLIP result must influence the output even with caption overlap.
    assert hits[0].node_id == "1"
    assert len({node.node_id for node in hits}) == len(hits)


def test_empty_image_index_returns_no_results(retrieval):
    retrieval[1].query.return_value = SimpleNamespace(nodes=None)
    assert rag.search("diagram", "selected-pdf", kind="image_clip") == []


@pytest.mark.parametrize("query, top_k", [("  ", 3), ("diagram", 0), ("diagram " * 100, 3)])
def test_invalid_clip_query_fails_before_loading_models(retrieval, query, top_k):
    with pytest.raises(ValueError):
        rag.search(query, "selected-pdf", kind="image_clip", top_k=top_k)
    retrieval[3].get_query_embedding.assert_not_called()
    retrieval[1].query.assert_not_called()


def test_streamlit_clip_search_displays_images_without_calling_qwen(monkeypatch, tmp_path):
    from PIL import Image
    from streamlit.testing.v1 import AppTest

    image_path = tmp_path / "figure.png"
    Image.new("RGB", (16, 16), "white").save(image_path)
    figure = TextNode(text="Transformer diagram", metadata={
        "file": "example.pdf", "page": 1, "image_path": str(image_path),
    })
    search = Mock(return_value=[figure])
    answer = Mock()
    monkeypatch.setattr(rag, "is_indexed", lambda _: True)
    monkeypatch.setattr(rag, "search", search)
    monkeypatch.setattr(rag, "ask", answer)
    app = AppTest.from_file(str(rag.ROOT / "main.py")).run(timeout=30)
    app.text_input[1].set_value("encoder diagram")
    next(button for button in app.button if button.label == "Search images").click().run()

    assert not app.exception
    search.assert_called_once_with("encoder diagram", rag.pdf_id(rag.DEFAULT_PDF), kind="image_clip")
    answer.assert_not_called()
    assert len(app.get("image")) == 1
    assert any("example.pdf" in element.value for element in app.markdown)

    # A failed follow-up search clears the previous figures.
    search.side_effect = ValueError("Use a shorter image description.")
    next(button for button in app.button if button.label == "Search images").click().run()
    assert not app.exception
    assert len(app.get("image")) == 0
    assert "shorter" in app.error[0].value
