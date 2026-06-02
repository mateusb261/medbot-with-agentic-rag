"""
ingest/__init__.py
Pipeline de ingestão de documentos do MedBot.
"""
from .loader import load_document, load_directory
from .chunker import chunk_document, chunk_documents
from .embedder import Embedder, get_embedder

__all__ = [
    "load_document",
    "load_directory",
    "chunk_document",
    "chunk_documents",
    "Embedder",
    "get_embedder",
]
