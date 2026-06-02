"""
rag/__init__.py
Pipeline de recuperação e geração do MedBot.
"""
from .retriever import VectorStore, Retriever
from .generator import OllamaGenerator

__all__ = ["VectorStore", "Retriever", "OllamaGenerator"]
