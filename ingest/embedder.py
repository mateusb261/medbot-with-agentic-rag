"""
ingest/embedder.py
------------------
Geração de embeddings com modelo multilíngue open-source.

JUSTIFICATIVA DO MODELO:
  Modelo: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2

  Razões da escolha para o domínio clínico em Português:
  1. MULTILÍNGUE: treinado em 50+ idiomas incluindo PT-BR nativamente.
     Documentos clínicos em português são bem representados no espaço vetorial.
  2. DESEMPENHO: benchmark MTEB mostra boa performance em tarefas de
     recuperação semântica (semantic textual similarity > 0.85 em PT).
  3. TAMANHO: ~45M parâmetros, roda em CPU em <1s por chunk.
     Ideal para self-hosted sem GPU.
  4. GRATUITO E OPEN-SOURCE: licença Apache 2.0, sem custos de API.
  5. DIMENSÃO: 384 dimensões — balanceia precisão e eficiência de armazenamento.

  Alternativa avaliada: intfloat/multilingual-e5-large (560M params, 1024 dims)
  Descartada por: maior custo computacional sem ganho proporcional para FAQs curtas.
"""

import logging
from typing import List, Dict, Any, Optional

import numpy as np

logger = logging.getLogger(__name__)

# Nome do modelo padrão — pode ser sobrescrito via variável de ambiente
DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
EMBEDDING_DIM = 384  # dimensão de saída do modelo padrão


class Embedder:
    """
    Wrapper em torno do SentenceTransformer para geração de embeddings.
    Implementa cache de modelo e batch processing eficiente.
    """

    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name = model_name
        self._model = None  # carregamento lazy
        logger.info(f"Embedder configurado com modelo: {model_name}")

    def _load_model(self):
        """Carrega o modelo na primeira chamada (lazy loading)."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            logger.info(f"Carregando modelo de embedding: {self.model_name}")
            self._model = SentenceTransformer(self.model_name)
            logger.info("Modelo carregado com sucesso.")
        return self._model

    def embed_texts(
        self,
        texts: List[str],
        batch_size: int = 32,
        show_progress: bool = False,
    ) -> np.ndarray:
        """
        Gera embeddings para uma lista de textos.

        Args:
            texts: lista de strings para embedar
            batch_size: tamanho do lote para processamento eficiente
            show_progress: exibe barra de progresso (útil para ingestão inicial)

        Returns:
            Array numpy de shape (len(texts), EMBEDDING_DIM)
        """
        model = self._load_model()
        embeddings = model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=True,  # normaliza para similaridade cosseno
            convert_to_numpy=True,
        )
        return embeddings

    def embed_query(self, query: str) -> np.ndarray:
        """
        Gera embedding para uma query do usuário.
        Prefixo 'query:' melhora retrieval em modelos de instrução.
        """
        # Alguns modelos E5 usam prefixo de instrução — MiniLM não precisa,
        # mas mantemos a interface genérica para troca fácil de modelo.
        return self.embed_texts([query])[0]

    def embed_chunks(
        self,
        chunks: List[Dict[str, Any]],
        show_progress: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Adiciona campo 'embedding' a cada chunk da lista.

        Retorna a mesma lista com embeddings incluídos.
        """
        texts = [chunk["text"] for chunk in chunks]
        logger.info(f"Gerando embeddings para {len(texts)} chunks...")

        embeddings = self.embed_texts(texts, show_progress=show_progress)

        for chunk, emb in zip(chunks, embeddings):
            chunk["embedding"] = emb.tolist()  # serializa para JSON/ChromaDB

        logger.info("Embeddings gerados com sucesso.")
        return chunks

    def get_model_info(self) -> Dict[str, Any]:
        """Retorna metadados do modelo para documentação."""
        return {
            "model_name": self.model_name,
            "embedding_dim": EMBEDDING_DIM,
            "max_seq_length": 128,  # MiniLM
            "normalize": True,
            "similarity_metric": "cosine",
        }


# Instância singleton (reutilizada entre chamadas para evitar recarregamento)
_embedder_instance: Optional[Embedder] = None


def get_embedder(model_name: str = DEFAULT_MODEL) -> Embedder:
    """Retorna (ou cria) a instância singleton do Embedder."""
    global _embedder_instance
    if _embedder_instance is None or _embedder_instance.model_name != model_name:
        _embedder_instance = Embedder(model_name)
    return _embedder_instance
