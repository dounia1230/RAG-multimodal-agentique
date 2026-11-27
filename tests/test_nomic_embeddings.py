"""Check the Nomic retrieval contract without requiring Ollama or PostgreSQL."""

from types import SimpleNamespace
from unittest.mock import Mock

import rag


def test_document_and_query_embeddings_use_nomic_task_prefixes(monkeypatch):
    rag.text_model.cache_clear()
    try:
        model = rag.text_model()
        embed = Mock(return_value=SimpleNamespace(embeddings=[[0.1] * 768, [0.2] * 768]))
        monkeypatch.setattr(model, "_client", SimpleNamespace(embed=embed))

        documents = model.get_text_embedding_batch(["Transformer architecture", "BLEU scores"])
        assert len(documents) == 2
        assert all(len(vector) == 768 for vector in documents)
        assert embed.call_args.kwargs["model"] == "nomic-embed-text"
        assert embed.call_args.kwargs["input"] == [
            "search_document: Transformer architecture", "search_document: BLEU scores",
        ]

        query = model.get_query_embedding("What is attention?")
        assert len(query) == 768
        assert embed.call_args.kwargs["input"] == "search_query: What is attention?"
    finally:
        rag.text_model.cache_clear()


def test_nomic_uses_a_new_table_with_compatible_vector_dimensions(monkeypatch):
    factory = Mock(side_effect=["text_store", "image_store"])
    monkeypatch.setattr(rag.PGVectorStore, "from_params", factory)
    rag.stores.cache_clear()
    try:
        assert rag.stores() == ("text_store", "image_store")
        text_config, image_config = [call.kwargs for call in factory.call_args_list]
        assert text_config["table_name"] == "course_nomic_text_v1"
        assert text_config["embed_dim"] == 768
        assert image_config["table_name"] == "course_images_v1"
        assert image_config["embed_dim"] == 512
    finally:
        rag.stores.cache_clear()
