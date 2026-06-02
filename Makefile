# MedBot — Makefile
# Atalhos para as operações mais comuns do projeto
#
# Uso: make <alvo>
# Ex:  make install
#      make ingest
#      make run-api

.PHONY: help install ingest run-api run-ui run-all test eval figures demo clean

# ── Configuração ──────────────────────────────────────────────────────────────
PYTHON    := python3
PIP       := pip
DOCS_DIR  := data/sample_docs
CHROMA    := ./chroma_db

help:  ## Mostra esta ajuda
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
	  | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'
	@echo ""

# ── Instalação ────────────────────────────────────────────────────────────────
install:  ## Instala todas as dependências Python
	$(PIP) install -r requirements.txt

install-dev:  ## Instala dependências incluindo ferramentas de dev
	$(PIP) install -r requirements.txt
	$(PIP) install jupyter notebook scikit-learn

# ── Ollama ────────────────────────────────────────────────────────────────────
ollama-pull:  ## Baixa o modelo llama3.2:3b no Ollama
	ollama pull llama3.2:3b

ollama-serve:  ## Inicia o servidor Ollama em background
	ollama serve &

# ── Dados ─────────────────────────────────────────────────────────────────────
ingest:  ## Ingere os documentos de exemplo no ChromaDB
	$(PYTHON) scripts/ingest_all.py --docs-dir $(DOCS_DIR) --chroma-dir $(CHROMA)

ingest-reset:  ## Limpa e re-ingere todos os documentos
	$(PYTHON) scripts/ingest_all.py --docs-dir $(DOCS_DIR) --chroma-dir $(CHROMA) --reset

# ── Serviços ──────────────────────────────────────────────────────────────────
run-api:  ## Inicia a API FastAPI na porta 8000
	uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

run-ui:  ## Inicia a interface Streamlit na porta 8501
	streamlit run app/streamlit_app.py --server.port 8501

run-all:  ## Inicia API e Streamlit simultaneamente
	@echo "Iniciando API e Streamlit..."
	uvicorn api.main:app --host 0.0.0.0 --port 8000 & \
	streamlit run app/streamlit_app.py --server.port 8501

# ── Docker ────────────────────────────────────────────────────────────────────
docker-up:  ## Sobe a stack completa com Docker Compose
	docker-compose up -d

docker-down:  ## Derruba a stack Docker
	docker-compose down

docker-logs:  ## Mostra logs dos containers
	docker-compose logs -f

# ── Demo ──────────────────────────────────────────────────────────────────────
demo:  ## Roda o demo interativo no terminal
	$(PYTHON) scripts/demo_cli.py

demo-batch:  ## Roda as perguntas pré-definidas e sai
	$(PYTHON) scripts/demo_cli.py --mode batch

# ── Testes ────────────────────────────────────────────────────────────────────
test:  ## Roda testes unitários (sem Ollama necessário)
	pytest tests/ -v -k "not slow" --tb=short

test-all:  ## Roda todos os testes incluindo integração (requer Ollama)
	pytest tests/ -v --tb=short

test-coverage:  ## Roda testes com cobertura de código
	pytest tests/ -k "not slow" --cov=ingest --cov=rag --cov=api \
	       --cov-report=html --cov-report=term-missing

# ── Avaliação ─────────────────────────────────────────────────────────────────
eval:  ## Roda avaliação manual do pipeline (requer Ollama)
	$(PYTHON) evaluation/evaluate.py

figures:  ## Gera todas as figuras de avaliação
	$(PYTHON) evaluation/plot_metrics.py

notebook:  ## Abre o notebook de demonstração
	jupyter notebook notebooks/demo_pipeline.ipynb

# ── Limpeza ───────────────────────────────────────────────────────────────────
clean:  ## Remove arquivos temporários e cache
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name "htmlcov" -exec rm -rf {} + 2>/dev/null || true
	rm -f .coverage
	@echo "✅ Limpeza concluída"

clean-db:  ## Remove o banco ChromaDB (CUIDADO: apaga todos os dados)
	rm -rf $(CHROMA)
	@echo "✅ ChromaDB removido"

# ── Setup completo (onboarding) ───────────────────────────────────────────────
setup: install ollama-pull ingest  ## Instalação completa + modelo + dados
	@echo ""
	@echo "✅ MedBot configurado e pronto!"
	@echo "   API:       make run-api   → http://localhost:8000/docs"
	@echo "   Interface: make run-ui    → http://localhost:8501"
	@echo "   Demo CLI:  make demo"
