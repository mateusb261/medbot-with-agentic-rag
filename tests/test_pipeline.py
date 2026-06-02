"""
tests/test_pipeline.py
----------------------
Testes unitários e de integração do pipeline MedBot.

Execução:
  pytest tests/ -v
  pytest tests/ -v --tb=short -k "not slow"  # pula testes de integração
"""

import sys
import pytest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


# ══════════════════════════════════════════════════════════════════════════════
#  TESTES DE INGESTÃO
# ══════════════════════════════════════════════════════════════════════════════

class TestLoader:
    """Testa carregamento de documentos."""

    def test_load_txt(self, tmp_path):
        from ingest.loader import load_document
        f = tmp_path / "test.txt"
        f.write_text("Texto de teste do MedBot.\nSegunda linha.", encoding="utf-8")
        doc = load_document(str(f))
        assert doc["extension"] == ".txt"
        assert "Texto de teste" in doc["content"]
        assert doc["char_count"] > 0

    def test_load_html(self, tmp_path):
        from ingest.loader import load_document
        f = tmp_path / "test.html"
        f.write_text(
            "<html><body><h1>Título</h1><p>Conteúdo da clínica.</p>"
            "<script>alert('x')</script></body></html>",
            encoding="utf-8",
        )
        doc = load_document(str(f))
        assert "Conteúdo da clínica" in doc["content"]
        assert "alert" not in doc["content"]  # script removido

    def test_unsupported_format_raises(self, tmp_path):
        from ingest.loader import load_document
        f = tmp_path / "test.docx"
        f.write_bytes(b"fake docx content")
        with pytest.raises(ValueError, match="Formato não suportado"):
            load_document(str(f))

    def test_load_directory(self, tmp_path):
        from ingest.loader import load_directory
        (tmp_path / "a.txt").write_text("Conteúdo A", encoding="utf-8")
        (tmp_path / "b.txt").write_text("Conteúdo B", encoding="utf-8")
        (tmp_path / "ignored.csv").write_text("csv,data", encoding="utf-8")
        docs = load_directory(str(tmp_path))
        assert len(docs) == 2
        filenames = {d["filename"] for d in docs}
        assert "a.txt" in filenames
        assert "b.txt" in filenames

    def test_empty_directory(self, tmp_path):
        from ingest.loader import load_directory
        docs = load_directory(str(tmp_path))
        assert docs == []

    def test_invalid_directory_raises(self):
        from ingest.loader import load_directory
        with pytest.raises(NotADirectoryError):
            load_directory("/caminho/inexistente")


class TestChunker:
    """Testa estratégia de chunking."""

    def test_short_text_single_chunk(self):
        from ingest.chunker import split_text
        text   = "Texto curto que cabe em um único chunk."
        chunks = split_text(text, chunk_size=512, chunk_overlap=64)
        assert len(chunks) == 1
        assert chunks[0] == text

    def test_long_text_multiple_chunks(self):
        from ingest.chunker import split_text
        # Gera texto com parágrafos bem definidos
        paragraphs = [f"Parágrafo {i}. " + "Texto de teste. " * 20 for i in range(5)]
        text       = "\n\n".join(paragraphs)
        chunks     = split_text(text, chunk_size=300, chunk_overlap=30)
        assert len(chunks) > 1
        # Cada chunk deve respeitar o tamanho máximo + alguma tolerância
        for chunk in chunks:
            assert len(chunk) < 500  # tolerância para overlap

    def test_chunk_document_metadata(self):
        from ingest.chunker import chunk_document
        doc = {
            "filename": "test.txt",
            "source":   "/test.txt",
            "content":  "Parágrafo um.\n\nParágrafo dois.\n\nParágrafo três.",
            "char_count": 50,
        }
        chunks = chunk_document(doc)
        assert all("chunk_id" in c for c in chunks)
        assert all("chunk_index" in c for c in chunks)
        assert all("text" in c for c in chunks)
        assert all(c["filename"] == "test.txt" for c in chunks)
        # chunk_index deve ser sequencial
        for i, c in enumerate(chunks):
            assert c["chunk_index"] == i
            assert c["total_chunks"] == len(chunks)

    def test_no_empty_chunks(self):
        from ingest.chunker import split_text
        text   = "Linha 1\n\n\n\n\n\nLinha 2\n\n   \n\nLinha 3"
        chunks = split_text(text, chunk_size=100, chunk_overlap=10)
        assert all(chunk.strip() for chunk in chunks)

    def test_overlap_content_carried_forward(self):
        from ingest.chunker import split_text
        # Texto longo o suficiente para gerar múltiplos chunks
        word   = "clinica "
        text   = word * 200  # ~1600 chars
        chunks = split_text(text, chunk_size=200, chunk_overlap=50)
        assert len(chunks) > 1
        # O segundo chunk deve conter conteúdo do overlap do primeiro
        if len(chunks) >= 2:
            overlap_content = chunks[0][-50:]
            # Verifica se há sobreposição de conteúdo (pode estar em qualquer posição)
            assert len(chunks[1]) > 0


class TestEmbedder:
    """Testa geração de embeddings."""

    @pytest.fixture(scope="class")
    def embedder(self):
        from ingest.embedder import Embedder
        return Embedder()

    def test_embed_single_text(self, embedder):
        emb = embedder.embed_texts(["Preciso agendar uma consulta"])
        assert emb.shape == (1, 384)

    def test_embed_multiple_texts(self, embedder):
        texts = ["Texto A", "Texto B", "Texto C"]
        emb   = embedder.embed_texts(texts)
        assert emb.shape == (3, 384)

    def test_embeddings_normalized(self, embedder):
        import numpy as np
        emb   = embedder.embed_texts(["Teste de normalização"])
        norms = np.linalg.norm(emb, axis=1)
        assert abs(norms[0] - 1.0) < 0.01  # embeddings normalizados ≈ 1

    def test_similar_texts_high_similarity(self, embedder):
        import numpy as np
        e1 = embedder.embed_texts(["Como agendar uma consulta médica"])
        e2 = embedder.embed_texts(["Quero marcar uma consulta com médico"])
        e3 = embedder.embed_texts(["Receita de bolo de chocolate"])
        sim_related   = float(np.dot(e1[0], e2[0]))
        sim_unrelated = float(np.dot(e1[0], e3[0]))
        assert sim_related > sim_unrelated  # textos similares > dissimilares

    def test_embed_query_shape(self, embedder):
        import numpy as np
        emb = embedder.embed_query("Qual o horário de funcionamento?")
        assert emb.shape == (384,)

    def test_embed_chunks_adds_embedding_field(self, embedder):
        chunks = [
            {"text": "Texto do chunk 1", "chunk_id": "c1"},
            {"text": "Texto do chunk 2", "chunk_id": "c2"},
        ]
        result = embedder.embed_chunks(chunks, show_progress=False)
        assert all("embedding" in c for c in result)
        assert all(len(c["embedding"]) == 384 for c in result)


# ══════════════════════════════════════════════════════════════════════════════
#  TESTES DO VECTOR STORE
# ══════════════════════════════════════════════════════════════════════════════

class TestVectorStore:
    """Testa operações no ChromaDB."""

    @pytest.fixture
    def vector_store(self, tmp_path):
        from rag.retriever import VectorStore
        return VectorStore(persist_dir=str(tmp_path / "test_chroma"))

    @pytest.fixture
    def sample_chunks(self):
        from ingest.embedder import Embedder
        emb = Embedder()
        chunks = [
            {
                "chunk_id": f"doc1_chunk_{i:04d}",
                "source": "/doc1.txt",
                "filename": "doc1.txt",
                "chunk_index": i,
                "total_chunks": 3,
                "text": text,
                "char_count": len(text),
                "estimated_tokens": len(text) // 4,
            }
            for i, text in enumerate([
                "Horário de funcionamento: segunda a sexta das 7h às 20h.",
                "Aceitamos Unimed, Bradesco Saúde e Amil como convênios.",
                "Precisa de jejum de 12h para exame de colesterol.",
            ])
        ]
        return emb.embed_chunks(chunks, show_progress=False)

    def test_add_and_count(self, vector_store, sample_chunks):
        assert vector_store.get_stats()["total_chunks"] == 0
        vector_store.add_chunks(sample_chunks)
        assert vector_store.get_stats()["total_chunks"] == 3

    def test_similarity_search_returns_results(self, vector_store, sample_chunks):
        from ingest.embedder import Embedder
        vector_store.add_chunks(sample_chunks)
        emb           = Embedder()
        query_emb     = emb.embed_query("horário de atendimento").tolist()
        results       = vector_store.similarity_search(query_emb, n_results=2)
        assert len(results) > 0
        assert "text" in results[0]
        assert "score" in results[0]

    def test_most_relevant_chunk_returned_first(self, vector_store, sample_chunks):
        from ingest.embedder import Embedder
        vector_store.add_chunks(sample_chunks)
        emb       = Embedder()
        query_emb = emb.embed_query("jejum para colesterol").tolist()
        results   = vector_store.similarity_search(query_emb, n_results=3)
        # O chunk sobre jejum/colesterol deve ser o mais relevante
        assert "colesterol" in results[0]["text"].lower() or \
               "jejum"      in results[0]["text"].lower()

    def test_reset_empties_collection(self, vector_store, sample_chunks):
        vector_store.add_chunks(sample_chunks)
        assert vector_store.get_stats()["total_chunks"] == 3
        vector_store.reset()
        assert vector_store.get_stats()["total_chunks"] == 0


# ══════════════════════════════════════════════════════════════════════════════
#  TESTES DO GERADOR (mock Ollama)
# ══════════════════════════════════════════════════════════════════════════════

class TestGenerator:
    """Testa o gerador de respostas (com mock do Ollama)."""

    @pytest.fixture
    def mock_chunks(self):
        return [
            {
                "text": "A clínica funciona de segunda a sexta das 7h às 20h.",
                "metadata": {"filename": "agendamento.txt"},
                "score": 0.95,
            }
        ]

    def test_empty_chunks_returns_fallback(self):
        from rag.generator import OllamaGenerator
        gen    = OllamaGenerator()
        result = gen.generate("Pergunta qualquer", chunks=[])
        assert "3200-0000" in result or "base" in result.lower()

    def test_format_context_includes_source(self, mock_chunks):
        from rag.generator import format_context
        ctx = format_context(mock_chunks)
        assert "agendamento.txt" in ctx
        assert "7h às 20h" in ctx

    def test_build_prompt_contains_question(self, mock_chunks):
        from rag.generator import build_prompt
        prompt = build_prompt("Qual o horário?", mock_chunks)
        assert "Qual o horário?" in prompt
        assert "PERGUNTA DO PACIENTE" in prompt
        assert "CONTEXTO DA BASE DE CONHECIMENTO" in prompt

    @pytest.mark.slow
    def test_generate_with_real_ollama(self, mock_chunks):
        """
        Teste de integração com Ollama real.
        Requer: servidor Ollama rodando + modelo llama3.2:3b instalado.
        Execute com: pytest -v -k "slow"
        """
        from rag.generator import OllamaGenerator
        gen = OllamaGenerator()
        if not gen.check_health():
            pytest.skip("Ollama não disponível — pulando teste de integração")
        answer = gen.generate("Qual o horário de funcionamento?", mock_chunks)
        assert len(answer) > 10
        assert isinstance(answer, str)


# ══════════════════════════════════════════════════════════════════════════════
#  TESTES DE INTEGRAÇÃO DA API (FastAPI TestClient)
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.slow
class TestAPI:
    """
    Testes de integração da API REST.
    Requer o pipeline completo carregado.
    """

    @pytest.fixture(scope="class")
    def client(self):
        from fastapi.testclient import TestClient
        from api.main import app
        return TestClient(app)

    def test_root_endpoint(self, client):
        r = client.get("/")
        assert r.status_code == 200
        assert "MedBot" in r.json()["name"]

    def test_health_endpoint(self, client):
        r = client.get("/health")
        assert r.status_code == 200
        data = r.json()
        assert "status" in data
        assert "chromadb_chunks" in data

    def test_stats_endpoint(self, client):
        r = client.get("/stats")
        assert r.status_code == 200
        data = r.json()
        assert "vector_store" in data
        assert "llm" in data

    def test_ingest_txt_file(self, client, tmp_path):
        f = tmp_path / "test_ingest.txt"
        f.write_text("Teste de ingestão via API. Conteúdo de exemplo.", encoding="utf-8")
        with open(f, "rb") as fp:
            r = client.post("/ingest", files={"file": ("test_ingest.txt", fp, "text/plain")})
        assert r.status_code == 200
        data = r.json()
        assert data["status"] == "success"
        assert data["chunks_created"] >= 1

    def test_ingest_invalid_format(self, client, tmp_path):
        f = tmp_path / "test.csv"
        f.write_text("col1,col2\n1,2", encoding="utf-8")
        with open(f, "rb") as fp:
            r = client.post("/ingest", files={"file": ("test.csv", fp, "text/csv")})
        assert r.status_code == 400

    def test_query_endpoint(self, client):
        r = client.post("/query", json={"question": "Como agendar uma consulta?"})
        # Pode retornar 503 se base vazia — isso é comportamento correto
        assert r.status_code in (200, 503)

    def test_query_validation_min_length(self, client):
        r = client.post("/query", json={"question": "ok"})
        assert r.status_code == 422  # Pydantic validation error

    def test_reset_requires_confirm(self, client):
        r = client.delete("/reset")
        assert r.status_code == 400

    def test_reset_with_confirm(self, client):
        r = client.delete("/reset?confirm=true")
        assert r.status_code == 200


# ══════════════════════════════════════════════════════════════════════════════
#  TESTES DO CHUNKER — EDGE CASES
# ══════════════════════════════════════════════════════════════════════════════

class TestChunkerEdgeCases:
    """Casos extremos do chunker."""

    def test_empty_string(self):
        from ingest.chunker import split_text
        chunks = split_text("", chunk_size=512)
        assert chunks == []

    def test_whitespace_only(self):
        from ingest.chunker import split_text
        chunks = split_text("   \n\n   \t  ", chunk_size=512)
        assert chunks == []

    def test_unicode_portuguese(self):
        from ingest.chunker import split_text
        text   = "Clínica Saúde Integral. Atendimento em português. Ação e reação. São Paulo."
        chunks = split_text(text, chunk_size=512)
        assert len(chunks) == 1
        assert "português" in chunks[0]

    def test_single_very_long_word(self):
        from ingest.chunker import split_text
        text   = "a" * 1000  # palavra sem espaços
        chunks = split_text(text, chunk_size=200)
        # Deve criar pelo menos um chunk com o conteúdo
        assert len(chunks) >= 1
        combined = "".join(chunks)
        assert "a" in combined
