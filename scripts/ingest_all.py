"""
scripts/ingest_all.py
---------------------
Script de ingestão inicial — popula o ChromaDB com os documentos de exemplo.

Uso:
  python scripts/ingest_all.py
  python scripts/ingest_all.py --docs-dir ./meus_documentos
  python scripts/ingest_all.py --reset  # limpa base antes de re-ingerir
"""

import argparse
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Ingestão de documentos no MedBot RAG"
    )
    parser.add_argument(
        "--docs-dir",
        default="./data/sample_docs",
        help="Diretório com documentos para ingerir",
    )
    parser.add_argument(
        "--chroma-dir",
        default=os.getenv("CHROMA_DIR", "./chroma_db"),
        help="Diretório de persistência do ChromaDB",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=512,
        help="Tamanho máximo do chunk em caracteres",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=64,
        help="Sobreposição entre chunks em caracteres",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Limpa a base antes de re-ingerir",
    )
    args = parser.parse_args()

    # Importações após argparse para não atrasar --help
    from ingest.loader import load_directory
    from ingest.chunker import chunk_documents
    from ingest.embedder import get_embedder
    from rag.retriever import VectorStore

    logger.info("=" * 50)
    logger.info("MedBot — Pipeline de Ingestão")
    logger.info("=" * 50)

    # 1. Inicializa componentes
    logger.info(f"ChromaDB: {args.chroma_dir}")
    vs  = VectorStore(persist_dir=args.chroma_dir)
    emb = get_embedder()

    if args.reset:
        logger.warning("Resetando base de conhecimento...")
        vs.reset()

    # 2. Carrega documentos
    logger.info(f"\n📂 Carregando documentos de: {args.docs_dir}")
    docs = load_directory(args.docs_dir)
    if not docs:
        logger.error("Nenhum documento encontrado. Verifique o diretório.")
        sys.exit(1)

    # 3. Chunking
    logger.info(f"\n✂️  Dividindo em chunks ({args.chunk_size} chars, overlap {args.chunk_overlap})...")
    chunks = chunk_documents(docs, args.chunk_size, args.chunk_overlap)

    # 4. Embedding
    logger.info(f"\n🔢 Gerando embeddings para {len(chunks)} chunks...")
    chunks = emb.embed_chunks(chunks, show_progress=True)

    # 5. Indexação
    logger.info(f"\n💾 Indexando no ChromaDB...")
    vs.add_chunks(chunks)

    # 6. Sumário
    stats = vs.get_stats()
    logger.info("\n" + "=" * 50)
    logger.info("✅ Ingestão concluída!")
    logger.info(f"   Documentos processados : {len(docs)}")
    logger.info(f"   Chunks criados         : {len(chunks)}")
    logger.info(f"   Total no ChromaDB      : {stats['total_chunks']}")
    logger.info("=" * 50)


if __name__ == "__main__":
    main()
