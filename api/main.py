"""
api/main.py
-----------
API REST do MedBot — construída com FastAPI.

Endpoints:
  POST /ingest          → Ingestão de documentos (upload de arquivos)
  POST /query           → Pergunta ao FAQ com resposta completa
  GET  /query/stream    → Pergunta com resposta em streaming (SSE)
  GET  /health          → Status do sistema (Ollama, ChromaDB)
  GET  /stats           → Estatísticas do banco vetorial
  DELETE /reset         → Limpa a base de conhecimento (admin)
  GET  /docs            → Documentação Swagger (automática pelo FastAPI)
"""

import logging
import os
import tempfile
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, UploadFile, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel, Field

# Imports internos
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from ingest.loader import load_document
from ingest.chunker import chunk_document
from ingest.embedder import get_embedder
from rag.retriever import VectorStore, Retriever
from rag.generator import OllamaGenerator

# ---- Configuração ----
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

PERSIST_DIR   = os.getenv("CHROMA_DIR", "./chroma_db")
OLLAMA_MODEL  = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
OLLAMA_URL    = os.getenv("OLLAMA_API_URL", "http://localhost:11434")

# ---- Instâncias globais (carregadas na inicialização) ----
embedder      = get_embedder()
vector_store  = VectorStore(persist_dir=PERSIST_DIR)
retriever     = Retriever(vector_store=vector_store, embedder=embedder)
generator     = OllamaGenerator(model=OLLAMA_MODEL, api_url=OLLAMA_URL)

# ---- Aplicação FastAPI ----
app = FastAPI(
    title="MedBot — FAQ Inteligente para Clínicas",
    description="""
## MedBot API

Pipeline RAG para responder perguntas de pacientes sobre serviços clínicos.

### Fluxo de uso:
1. **Ingestão**: envie documentos (PDF, TXT, HTML) via `/ingest`
2. **Consulta**: faça perguntas via `/query`

### Modelo de linguagem:
- LLM: `llama3.2:3b` (via Ollama, self-hosted, open-source)
- Embedding: `paraphrase-multilingual-MiniLM-L12-v2` (sentence-transformers)
- Vector DB: ChromaDB (local, persistente)

### Repositório: https://github.com/seu-usuario/medbot
    """,
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---- Modelos Pydantic ----

class QueryRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        max_length=500,
        description="Pergunta do paciente em linguagem natural",
        example="Quais planos de saúde vocês aceitam?",
    )
    top_k: int = Field(
        default=4,
        ge=1,
        le=10,
        description="Número de chunks a recuperar",
    )
    filter_filename: Optional[str] = Field(
        default=None,
        description="Filtrar busca por documento específico",
        example="convenios.txt",
    )

class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: List[dict]
    model: str
    chunks_retrieved: int

class IngestResponse(BaseModel):
    filename: str
    chunks_created: int
    char_count: int
    status: str

class HealthResponse(BaseModel):
    status: str
    ollama_available: bool
    ollama_model: str
    chromadb_chunks: int
    embedding_model: str

# ---- Endpoints ----

@app.get("/health", response_model=HealthResponse, tags=["Sistema"])
async def health_check():
    """
    Verifica o status de todos os componentes do sistema.

    Retorna informações sobre:
    - Disponibilidade do servidor Ollama
    - Quantidade de chunks indexados no ChromaDB
    - Modelo de embedding configurado
    """
    ollama_ok  = generator.check_health()
    stats      = vector_store.get_stats()
    model_info = embedder.get_model_info()

    return HealthResponse(
        status="ok" if ollama_ok else "degraded",
        ollama_available=ollama_ok,
        ollama_model=OLLAMA_MODEL,
        chromadb_chunks=stats["total_chunks"],
        embedding_model=model_info["model_name"],
    )


@app.get("/stats", tags=["Sistema"])
async def get_stats():
    """
    Retorna estatísticas detalhadas do banco vetorial e configuração do sistema.
    """
    return {
        "vector_store": vector_store.get_stats(),
        "embedding_model": embedder.get_model_info(),
        "llm": {
            "model": OLLAMA_MODEL,
            "api_url": OLLAMA_URL,
            "available_models": generator.list_models(),
        },
        "retriever": {
            "top_k": retriever.top_k,
            "top_k_initial": retriever.top_k_initial,
            "reranker_enabled": retriever.use_reranker,
        },
    }


@app.post("/ingest", response_model=IngestResponse, tags=["Ingestão"])
async def ingest_document(file: UploadFile = File(...)):
    """
    Faz upload e ingestão de um documento na base de conhecimento.

    **Formatos aceitos:** PDF, TXT, HTML, MD

    **Processo:**
    1. Salva o arquivo temporariamente
    2. Extrai texto conforme o formato
    3. Divide em chunks (512 chars, overlap 64)
    4. Gera embeddings (MiniLM multilíngue)
    5. Indexa no ChromaDB

    **Exemplo curl:**
    ```bash
    curl -X POST http://localhost:8000/ingest \\
      -F "file=@convenios.pdf"
    ```
    """
    allowed_exts = {".pdf", ".txt", ".html", ".htm", ".md"}
    ext = Path(file.filename).suffix.lower()
    if ext not in allowed_exts:
        raise HTTPException(
            status_code=400,
            detail=f"Formato não suportado: {ext}. Use: {allowed_exts}",
        )

    # Salva em arquivo temporário
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        # Pipeline de ingestão
        doc    = load_document(tmp_path)
        doc["filename"] = file.filename  # preserva nome original
        doc["source"]   = file.filename

        chunks = chunk_document(doc)
        chunks = embedder.embed_chunks(chunks, show_progress=False)
        vector_store.add_chunks(chunks)

        return IngestResponse(
            filename=file.filename,
            chunks_created=len(chunks),
            char_count=doc["char_count"],
            status="success",
        )
    except Exception as e:
        logger.error(f"Erro na ingestão: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        Path(tmp_path).unlink(missing_ok=True)


@app.post("/query", response_model=QueryResponse, tags=["Consulta"])
async def query(req: QueryRequest):
    """
    Responde uma pergunta usando o pipeline RAG completo.

    **Fluxo:**
    1. Gera embedding da pergunta
    2. Recupera top_k chunks mais relevantes do ChromaDB
    3. Aplica re-ranking com cross-encoder (se habilitado)
    4. Envia contexto + pergunta ao LLM (llama3.2:3b via Ollama)
    5. Retorna resposta com fontes citadas

    **Exemplo curl:**
    ```bash
    curl -X POST http://localhost:8000/query \\
      -H "Content-Type: application/json" \\
      -d '{"question": "Preciso de jejum para exame de colesterol?"}'
    ```

    **Exemplo Python:**
    ```python
    import requests
    r = requests.post("http://localhost:8000/query",
                      json={"question": "Como agendar uma consulta?"})
    print(r.json()["answer"])
    ```
    """
    if vector_store.get_stats()["total_chunks"] == 0:
        raise HTTPException(
            status_code=503,
            detail="Base de conhecimento vazia. Faça ingestão de documentos primeiro.",
        )

    # Ajusta top_k da requisição
    retriever.top_k = req.top_k

    chunks = retriever.retrieve(
        query=req.question,
        filter_filename=req.filter_filename,
    )
    answer = generator.generate(question=req.question, chunks=chunks)

    sources = [
        {
            "filename": c["metadata"].get("filename"),
            "score":    round(c.get("rerank_score", c.get("score", 0)), 3),
            "excerpt":  c["text"][:150] + "...",
        }
        for c in chunks
    ]

    return QueryResponse(
        question=req.question,
        answer=answer,
        sources=sources,
        model=OLLAMA_MODEL,
        chunks_retrieved=len(chunks),
    )


@app.get("/query/stream", tags=["Consulta"])
async def query_stream(question: str, top_k: int = 4):
    """
    Responde uma pergunta com streaming (Server-Sent Events).

    **Uso:** Conecte-se via EventSource no frontend para exibir tokens em tempo real.

    **Exemplo JavaScript:**
    ```javascript
    const es = new EventSource(
      `/query/stream?question=${encodeURIComponent("Como agendar?")}`
    );
    es.onmessage = (e) => process.stdout.write(e.data);
    ```
    """
    retriever.top_k = top_k
    chunks = retriever.retrieve(query=question)

    def event_stream():
        for token in generator.generate_stream(question=question, chunks=chunks):
            yield f"data: {token}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.delete("/reset", tags=["Admin"])
async def reset_database(confirm: bool = False):
    """
    ⚠️ **CUIDADO**: Remove TODOS os documentos da base de conhecimento.

    Requer `confirm=true` como query param para evitar uso acidental.

    **Uso:**
    ```bash
    curl -X DELETE "http://localhost:8000/reset?confirm=true"
    ```
    """
    if not confirm:
        raise HTTPException(
            status_code=400,
            detail="Adicione ?confirm=true para confirmar o reset.",
        )
    vector_store.reset()
    return {"status": "success", "message": "Base de conhecimento resetada."}


# ---- Rota raiz ----
@app.get("/", tags=["Sistema"])
async def root():
    return {
        "name":    "MedBot — FAQ Inteligente para Clínicas",
        "version": "1.0.0",
        "docs":    "/docs",
        "health":  "/health",
    }
