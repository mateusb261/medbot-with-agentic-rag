"""
app/streamlit_app.py
--------------------
Interface web do MedBot construída com Streamlit.

Funcionalidades:
  - Chat interativo com histórico de conversa
  - Upload de documentos para ingestão
  - Visualização das fontes utilizadas na resposta
  - Painel de status do sistema
  - Feedback por avaliação (polegar cima/baixo)

Para executar:
  streamlit run app/streamlit_app.py
"""

import sys
import os
from pathlib import Path

# Garante que os módulos internos sejam encontrados
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st

# ---- Configuração da página ----
st.set_page_config(
    page_title="MedBot — FAQ Clínica Saúde Integral",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---- Lazy import dos módulos RAG ----
@st.cache_resource(show_spinner="Carregando modelos de IA...")
def load_rag_pipeline():
    """Carrega o pipeline RAG uma única vez (cached entre sessões)."""
    from ingest.embedder import get_embedder
    from rag.retriever import VectorStore, Retriever
    from rag.agent import AgenticRAG

    persist_dir  = os.getenv("CHROMA_DIR", "./chroma_db")
    ollama_model = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
    ollama_url   = os.getenv("OLLAMA_API_URL", "http://localhost:11434")

    emb   = get_embedder()
    vs    = VectorStore(persist_dir=persist_dir)
    retr  = Retriever(vector_store=vs, embedder=emb)

    agent = AgenticRAG(
        retriever=retr,
        model=ollama_model,
        api_url=ollama_url
    )

    return emb, vs, retr, agent


# ---- CSS personalizado ----
# Detecta tema do Streamlit
theme = st.get_option("theme.base")

if theme == "dark":
    card_bg = "#262730"
    text_color = "#FAFAFA"
else:
    card_bg = "#FFFFFF"
    text_color = "#262730"

# CSS dinâmico
st.markdown(f"""
<style>
  .source-card {{
    background: {card_bg} !important;
    color: {text_color} !important;
    border-left: 4px solid #2196F3;
    padding: 10px 14px;
    border-radius: 4px;
    margin: 6px 0;
    font-size: 0.85em;
  }}
  .score-badge {{
    background: #2196F3;
    color: white;
    padding: 2px 8px;
    border-radius: 12px;
    font-size: 0.75em;
    margin-left: 8px;
  }}
  .status-ok   {{ color: #4CAF50; font-weight: bold; }}
  .status-err  {{ color: #f44336; font-weight: bold; }}
</style>
""", unsafe_allow_html=True)


# ---- Sidebar ----
with st.sidebar:
    st.image("https://img.icons8.com/color/96/hospital.png", width=60)
    st.title("MedBot")
    st.caption("FAQ Inteligente — Clínica Saúde Integral")
    st.divider()

    # Status do sistema
    st.subheader("🔧 Status do sistema")
    try:
        emb, vs, retr, agent = load_rag_pipeline()

        ollama_ok = agent.check_health()
        stats       = vs.get_stats()
        model_info  = emb.get_model_info()

        st.markdown(
            f"Ollama: <span class='{'status-ok' if ollama_ok else 'status-err'}'>"
            f"{'✓ Online' if ollama_ok else '✗ Offline'}</span>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"ChromaDB: <span class='status-ok'>✓ {stats['total_chunks']} chunks</span>",
            unsafe_allow_html=True,
        )
        st.caption(f"Modelo: {agent.llm.model}")
        st.caption(f"Embedding: MiniLM-L12 (384d)")
    except Exception as e:
        st.error(f"Erro ao carregar pipeline: {e}")

    st.divider()

    # Upload de documentos
    st.subheader("📄 Adicionar documentos")
    uploaded_files = st.file_uploader(
        "Arraste ou selecione arquivos",
        type=["pdf", "txt", "html", "md"],
        accept_multiple_files=True,
        help="Formatos aceitos: PDF, TXT, HTML, MD",
    )

    if uploaded_files and st.button("📥 Ingerir documentos", type="primary"):
        from ingest.loader import load_document
        from ingest.chunker import chunk_document
        import tempfile

        progress = st.progress(0, text="Processando...")
        for i, uf in enumerate(uploaded_files):
            with tempfile.NamedTemporaryFile(
                delete=False, suffix=Path(uf.name).suffix
            ) as tmp:
                tmp.write(uf.read())
                tmp_path = tmp.name
            try:
                doc = load_document(tmp_path)
                doc["filename"] = uf.name
                doc["source"]   = uf.name
                chunks = chunk_document(doc)
                chunks = emb.embed_chunks(chunks, show_progress=False)
                vs.add_chunks(chunks)
                st.success(f"✓ {uf.name}: {len(chunks)} chunks")
            except Exception as e:
                st.error(f"✗ {uf.name}: {e}")
            finally:
                Path(tmp_path).unlink(missing_ok=True)
            progress.progress((i + 1) / len(uploaded_files))
        progress.empty()
        st.cache_resource.clear()
        st.rerun()

    st.divider()

    # Configurações
    st.subheader("⚙️ Configurações")
    top_k = st.slider(
        "Chunks recuperados (top-k)",
        min_value=1, max_value=8, value=4,
        help="Quantidade de trechos usados como contexto para a resposta",
    )
    show_sources = st.toggle("Mostrar fontes", value=True)
    use_streaming = st.toggle("Streaming de resposta", value=True)


# ---- Área principal — Chat ----
st.title("🏥 MedBot — FAQ Inteligente")
st.caption("Assistente virtual da Clínica Saúde Integral. Tire suas dúvidas sobre agendamentos, exames e convênios.")

# Inicializa histórico de chat na sessão
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Olá! Sou o MedBot, assistente virtual da Clínica Saúde Integral. "
                       "Como posso ajudar você hoje? 😊\n\n"
                       "Posso responder perguntas sobre:\n"
                       "- 📅 Agendamento de consultas\n"
                       "- 🏥 Especialidades disponíveis\n"
                       "- 💊 Preparo para exames\n"
                       "- 💳 Convênios e planos aceitos\n"
                       "- 📋 Políticas e informações gerais",
        }
    ]

# Exibe histórico
for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar="🤖" if msg["role"] == "assistant" else "👤"):
        st.markdown(msg["content"])
        if msg.get("sources") and show_sources:
            with st.expander(f"📚 Fontes utilizadas ({len(msg['sources'])} trechos)"):
                for src in msg["sources"]:
                    st.markdown(
                        f"<div class='source-card'>"
                        f"<strong>{src['filename']}</strong>"
                        f"<span class='score-badge'>{src['score']:.2f}</span><br>"
                        f"{src['excerpt']}"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

# Input do usuário
if prompt := st.chat_input("Digite sua pergunta..."):

    # Adiciona mensagem do usuário
    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    with st.chat_message("user", avatar="👤"):
        st.markdown(prompt)

    # Gera resposta
    with st.chat_message("assistant", avatar="🤖"):

        try:
            _, _, retr, agent = load_rag_pipeline()

            retr.top_k = top_k

            # Container para exibir o raciocínio do agente em tempo real
            with st.status("🤖 Agente pensando...", expanded=True) as status:
                def update_status(msg):
                    st.write(msg)
                
                result = agent.query(prompt, callback_fn=update_status)
                status.update(label="✅ Pesquisa concluída!", state="complete", expanded=False)

            answer = result["answer"]
            chunks = result["sources"]

            st.markdown(answer)

            sources = [
                {
                    "filename": c["metadata"].get("filename"),
                    "score": round(
                        c.get(
                            "rerank_score",
                            c.get("score", 0)
                        ),
                        3
                    ),
                    "excerpt": c["text"][:150] + "...",
                }
                for c in chunks
            ]

            if show_sources and sources:
                with st.expander(
                    f"📚 Fontes utilizadas ({len(sources)} trechos)"
                ):
                    for src in sources:
                        st.markdown(
                            f"<div class='source-card'>"
                            f"<strong>{src['filename']}</strong>"
                            f"<span class='score-badge'>{src['score']:.2f}</span><br>"
                            f"{src['excerpt']}"
                            f"</div>",
                            unsafe_allow_html=True,
                        )

        except Exception as e:

            answer = (
                f"⚠️ Erro ao processar sua pergunta: {e}"
            )

            sources = []

            st.error(answer)

    # Salva no histórico
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources if show_sources else [],
    })


# Botão para limpar histórico
if len(st.session_state.messages) > 1:
    if st.button("🗑️ Limpar conversa"):
        st.session_state.messages = st.session_state.messages[:1]
        st.rerun()
