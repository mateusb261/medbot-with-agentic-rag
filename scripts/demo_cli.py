#!/usr/bin/env python3
"""
scripts/demo_cli.py
-------------------
Demo interativo do MedBot via terminal.
Útil para demonstração ao vivo sem precisar de interface gráfica.

Uso:
  python scripts/demo_cli.py
  python scripts/demo_cli.py --mode batch   # roda perguntas pré-definidas
  python scripts/demo_cli.py --mode single  # responde uma pergunta e sai
"""

import argparse
import sys
import time
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

# ── Cores ANSI para o terminal ──────────────────────────────────────────────
RESET   = "\033[0m"
BOLD    = "\033[1m"
CYAN    = "\033[36m"
GREEN   = "\033[32m"
YELLOW  = "\033[33m"
BLUE    = "\033[34m"
MAGENTA = "\033[35m"
RED     = "\033[31m"
DIM     = "\033[2m"

# ── Perguntas pré-definidas para modo batch ──────────────────────────────────
DEMO_QUESTIONS = [
    "Quais planos de saúde vocês aceitam?",
    "Preciso fazer jejum para exame de colesterol?",
    "Como cancelo uma consulta sem ser cobrado?",
    "A clínica atende aos domingos?",
    "Qual o preparo para ultrassonografia abdominal?",
    "Vocês têm serviço de psicologia?",
    "Qual o nome do diretor da clínica?",   # fora do escopo — deve admitir
]


def print_banner():
    print(f"""
{CYAN}{BOLD}╔══════════════════════════════════════════════════════╗
║     🏥  MedBot — FAQ Inteligente para Clínicas       ║
║         Pipeline RAG com llama3.2:3b + ChromaDB      ║
╚══════════════════════════════════════════════════════╝{RESET}
""")


def print_sources(chunks):
    if not chunks:
        return
    print(f"\n{DIM}📚 Fontes consultadas:")
    for i, c in enumerate(chunks[:3], 1):
        score = c.get('rerank_score', c.get('score', 0))
        fname = c['metadata'].get('filename', 'desconhecido')
        print(f"   {i}. {fname} │ relevância: {score:.3f}")
        print(f"      {c['text'][:90]}...{RESET}")


def spinner(label: str, func, *args, **kwargs):
    """Executa func com spinner animado."""
    frames = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]
    result = [None]
    error  = [None]

    import threading

    def run():
        try:
            result[0] = func(*args, **kwargs)
        except Exception as e:
            error[0] = e

    thread = threading.Thread(target=run)
    thread.start()

    i = 0
    while thread.is_alive():
        print(f"\r{YELLOW}{frames[i % len(frames)]}{RESET} {label}...", end="", flush=True)
        time.sleep(0.1)
        i += 1

    print("\r" + " " * 50 + "\r", end="")  # limpa linha do spinner

    if error[0]:
        raise error[0]
    return result[0]


def ask(retriever, generator, question: str, show_sources: bool = True):
    print(f"\n{CYAN}❓ {question}{RESET}")
    print("─" * 60)

    # Retrieval
    t0 = time.time()
    chunks = spinner("Buscando contexto relevante", retriever.retrieve, question)
    t_retr = time.time() - t0

    # Geração
    t0 = time.time()
    answer = spinner("Gerando resposta", generator.generate, question, chunks)
    t_gen = time.time() - t0

    print(f"\n{GREEN}{BOLD}🤖 MedBot:{RESET}")
    print(f"{answer}")

    if show_sources:
        print_sources(chunks)

    print(f"\n{DIM}⏱  Retrieval: {t_retr:.2f}s │ LLM: {t_gen:.2f}s │ "
          f"Total: {t_retr + t_gen:.2f}s{RESET}")
    print("─" * 60)
    return answer


def mode_interactive(retriever, generator):
    """Modo interativo: o usuário digita perguntas livremente."""
    print(f"{YELLOW}💬 Modo interativo. Digite sua pergunta ou:{RESET}")
    print(f"   {DIM}'sair' / 'exit' / Ctrl+C para encerrar{RESET}")
    print(f"   {DIM}'demo' para rodar as perguntas pré-definidas{RESET}\n")

    while True:
        try:
            question = input(f"{BOLD}{MAGENTA}Você:{RESET} ").strip()
        except (KeyboardInterrupt, EOFError):
            print(f"\n{DIM}Encerrando MedBot. Até logo!{RESET}")
            break

        if not question:
            continue
        if question.lower() in ("sair", "exit", "quit", "q"):
            print(f"{DIM}Encerrando MedBot. Até logo!{RESET}")
            break
        if question.lower() == "demo":
            mode_batch(retriever, generator)
            continue

        ask(retriever, generator, question)


def mode_batch(retriever, generator):
    """Modo batch: roda o conjunto de perguntas pré-definidas."""
    print(f"\n{YELLOW}🎬 Modo demo — rodando {len(DEMO_QUESTIONS)} perguntas:{RESET}\n")
    for i, q in enumerate(DEMO_QUESTIONS, 1):
        print(f"{DIM}[{i}/{len(DEMO_QUESTIONS)}]{RESET}", end=" ")
        ask(retriever, generator, q, show_sources=(i == 1))
        time.sleep(0.5)


def mode_single(retriever, generator, question: str):
    """Responde uma única pergunta e sai."""
    ask(retriever, generator, question, show_sources=True)


# ── Entry point ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="MedBot — Demo CLI do pipeline RAG"
    )
    parser.add_argument(
        "--mode",
        choices=["interactive", "batch", "single"],
        default="interactive",
        help="Modo de operação (default: interactive)",
    )
    parser.add_argument(
        "--question",
        type=str,
        default=None,
        help="Pergunta para modo 'single'",
    )
    parser.add_argument(
        "--chroma-dir",
        default=os.getenv("CHROMA_DIR", "./chroma_db"),
    )
    parser.add_argument(
        "--model",
        default=os.getenv("OLLAMA_MODEL", "llama3.2:3b"),
    )
    parser.add_argument(
        "--no-reranker",
        action="store_true",
        help="Desabilita re-ranking cross-encoder",
    )
    args = parser.parse_args()

    print_banner()

    # ── Inicializa pipeline ───────────────────────────────────────────────────
    print(f"{BLUE}🔧 Inicializando pipeline RAG...{RESET}")

    from ingest.embedder import get_embedder
    from rag.retriever import VectorStore, Retriever
    from rag.generator import OllamaGenerator

    embedder = spinner("Carregando modelo de embedding", get_embedder)
    vs       = VectorStore(persist_dir=args.chroma_dir)
    stats    = vs.get_stats()

    if stats["total_chunks"] == 0:
        print(f"\n{RED}❌ Base de conhecimento vazia!{RESET}")
        print(f"   Execute primeiro: {BOLD}python scripts/ingest_all.py{RESET}")
        sys.exit(1)

    retriever = Retriever(
        vector_store=vs,
        embedder=embedder,
        use_reranker=not args.no_reranker,
    )
    generator = OllamaGenerator(model=args.model)

    if not generator.check_health():
        print(f"\n{RED}❌ Ollama não está disponível em localhost:11434{RESET}")
        print(f"   Inicie com: {BOLD}ollama serve{RESET}")
        print(f"   Baixe o modelo: {BOLD}ollama pull {args.model}{RESET}")
        sys.exit(1)

    # Status
    reranker_label = "✅ ativado" if retriever.use_reranker else "⚠️  desativado"
    print(f"\n{GREEN}✅ Sistema pronto!{RESET}")
    print(f"   LLM:        {BOLD}{args.model}{RESET} via Ollama")
    print(f"   Chunks:     {BOLD}{stats['total_chunks']}{RESET} documentos indexados")
    print(f"   Re-ranking: {reranker_label}")
    print()

    # ── Despacha para o modo selecionado ─────────────────────────────────────
    if args.mode == "interactive":
        mode_interactive(retriever, generator)
    elif args.mode == "batch":
        mode_batch(retriever, generator)
    elif args.mode == "single":
        if not args.question:
            print(f"{RED}Erro: --question é obrigatório no modo 'single'{RESET}")
            sys.exit(1)
        mode_single(retriever, generator, args.question)


if __name__ == "__main__":
    main()
