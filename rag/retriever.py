"""
rag/retriever.py
----------------
Recuperação semântica com ChromaDB + re-ranking opcional via cross-encoder.

ARQUITETURA DE RECUPERAÇÃO (bi-stage):
  Estágio 1 — Bi-encoder retrieval (ChromaDB):
    - Embed da query → busca por similaridade cosseno no banco vetorial
    - Recupera top_k_initial (default: 10) candidatos rapidamente
    - Complexidade: O(n) com suporte a HNSW index no ChromaDB

  Estágio 2 — Cross-encoder re-ranking (opcional):
    - Modelo: cross-encoder/ms-marco-MiniLM-L-6-v2
    - Pontua cada par (query, chunk) com atenção bidirecional completa
    - Mais preciso que bi-encoder, mas mais lento (roda apenas nos top_k_initial)
    - Retorna top_k (default: 4) chunks mais relevantes após re-ranking

JUSTIFICATIVA:
  O re-ranking melhora precisão em ~15-20% em benchmarks de QA clínico
  sem custo adicional de indexação, pois o cross-encoder só processa
  os poucos candidatos pré-filtrados, não a base completa.
"""

import logging
from typing import List, Dict, Any, Optional

logger = logging.getLogger(__name__)

CHROMA_COLLECTION = "medbot_docs"
DEFAULT_TOP_K          = 4    # chunks retornados ao LLM
DEFAULT_TOP_K_INITIAL  = 10   # candidatos antes do re-ranking


class VectorStore:
    """
    Wrapper sobre ChromaDB para armazenamento e recuperação vetorial.
    """

    def __init__(self, persist_dir: str = "./chroma_db"):
        import chromadb
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=CHROMA_COLLECTION,
            metadata={"hnsw:space": "cosine"},  # similaridade cosseno
        )
        logger.info(
            f"ChromaDB conectado. "
            f"Documentos na coleção: {self.collection.count()}"
        )

    def add_chunks(self, chunks: List[Dict[str, Any]]) -> None:
        """
        Indexa lista de chunks com seus embeddings no ChromaDB.
        Usa upsert para evitar duplicatas em re-ingestão.
        """
        if not chunks:
            logger.warning("Nenhum chunk para adicionar.")
            return

        ids        = [c["chunk_id"] for c in chunks]
        embeddings = [c["embedding"] for c in chunks]
        documents  = [c["text"] for c in chunks]
        metadatas  = [
            {
                "source":       c["source"],
                "filename":     c["filename"],
                "chunk_index":  c["chunk_index"],
                "total_chunks": c["total_chunks"],
                "char_count":   c["char_count"],
            }
            for c in chunks
        ]

        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )
        logger.info(f"{len(chunks)} chunks indexados no ChromaDB.")

    def similarity_search(
        self,
        query_embedding: List[float],
        n_results: int = DEFAULT_TOP_K_INITIAL,
        where: Optional[Dict] = None,
    ) -> List[Dict[str, Any]]:
        """
        Busca por similaridade cosseno no banco vetorial.

        Args:
            query_embedding: vetor da query (já normalizado)
            n_results: número de candidatos a retornar
            where: filtro opcional por metadados (ex: {"filename": "convenios.txt"})

        Returns:
            Lista de dicts com: text, metadata, distance, score
        """
        kwargs = {
            "query_embeddings": [query_embedding],
            "n_results": min(n_results, self.collection.count() or 1),
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where

        results = self.collection.query(**kwargs)

        retrieved = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            retrieved.append({
                "text":     doc,
                "metadata": meta,
                "distance": dist,
                "score":    1.0 - dist,  # converte distância → similaridade
            })

        return retrieved

    def get_stats(self) -> Dict[str, Any]:
        """Retorna estatísticas do banco vetorial."""
        return {
            "total_chunks": self.collection.count(),
            "collection_name": CHROMA_COLLECTION,
        }

    def reset(self) -> None:
        """Limpa a coleção (use com cuidado — remove todos os dados)."""
        self.client.delete_collection(CHROMA_COLLECTION)
        self.collection = self.client.get_or_create_collection(
            name=CHROMA_COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )
        logger.warning("Coleção ChromaDB resetada.")


class Retriever:
    """
    Pipeline de recuperação: bi-encoder (ChromaDB) + cross-encoder re-ranking.
    """

    def __init__(
        self,
        vector_store: VectorStore,
        embedder,
        use_reranker: bool = True,
        top_k: int = DEFAULT_TOP_K,
        top_k_initial: int = DEFAULT_TOP_K_INITIAL,
    ):
        self.vector_store  = vector_store
        self.embedder      = embedder
        self.use_reranker  = use_reranker
        self.top_k         = top_k
        self.top_k_initial = top_k_initial
        self._reranker     = None

        if use_reranker:
            self._load_reranker()

    def _load_reranker(self):
        """Carrega cross-encoder para re-ranking (lazy loading)."""
        try:
            from sentence_transformers import CrossEncoder
            self._reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
            logger.info("Cross-encoder re-ranker carregado.")
        except Exception as e:
            logger.warning(f"Não foi possível carregar re-ranker: {e}. "
                           "Usando apenas bi-encoder.")
            self.use_reranker = False

    def retrieve(
        self,
        query: str,
        filter_filename: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Recupera os chunks mais relevantes para a query.

        Fluxo:
          1. Embed da query
          2. Busca no ChromaDB (top_k_initial candidatos)
          3. Re-ranking com cross-encoder (se habilitado)
          4. Retorna top_k chunks

        Args:
            query: pergunta do usuário em linguagem natural
            filter_filename: opcional — filtra por documento específico

        Returns:
            Lista de até top_k chunks com score de relevância
        """
        # 1. Embedding da query
        query_embedding = self.embedder.embed_query(query).tolist()

        # 2. Busca vetorial inicial
        where = {"filename": filter_filename} if filter_filename else None
        candidates = self.vector_store.similarity_search(
            query_embedding,
            n_results=self.top_k_initial,
            where=where,
        )

        if not candidates:
            return []

        # 3. Re-ranking com cross-encoder
        if self.use_reranker and self._reranker and len(candidates) > self.top_k:
            pairs = [(query, c["text"]) for c in candidates]
            scores = self._reranker.predict(pairs)
            for candidate, score in zip(candidates, scores):
                candidate["rerank_score"] = float(score)
            candidates.sort(key=lambda x: x["rerank_score"], reverse=True)
            logger.debug(f"Re-ranking aplicado em {len(candidates)} candidatos.")
        else:
            # Sem re-ranking: ordena por score do bi-encoder
            candidates.sort(key=lambda x: x["score"], reverse=True)

        # 4. Retorna top_k
        return candidates[: self.top_k]
