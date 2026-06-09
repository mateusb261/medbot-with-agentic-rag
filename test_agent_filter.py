import os
import sys
from pathlib import Path

# Garante que os módulos internos sejam encontrados
sys.path.insert(0, str(Path(__file__).parent))

from ingest.embedder import get_embedder
from rag.retriever import VectorStore, Retriever
from rag.agent import AgenticRAG

def test_agent_with_filter():
    print("\n--- TESTANDO AGENTE COM FILTRO DE FILENAME ---\n")
    
    # 1. Setup
    persist_dir = "./chroma_db"
    ollama_model = "llama3.2:3b"
    ollama_url = "http://localhost:11434"

    emb = get_embedder()
    vs = VectorStore(persist_dir=persist_dir)
    retr = Retriever(vector_store=vs, embedder=emb)

    agent = AgenticRAG(
        retriever=retr,
        model=ollama_model,
        api_url=ollama_url
    )

    # 2. Pergunta que força o uso do filtro
    question = "O que o arquivo convenios.txt diz sobre a Unimed?"
    print(f"Pergunta: {question}")
    
    # 3. Execução
    result = agent.query(question)
    
    print("\n--- RESPOSTA FINAL ---")
    print(result["answer"])
    
    print("\n--- FONTES UTILIZADAS ---")
    for src in result["sources"]:
        print(f"- {src['metadata'].get('filename')}: {src['text'][:100]}...")

if __name__ == "__main__":
    test_agent_with_filter()
