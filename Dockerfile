# MedBot — Dockerfile
# Base: Python 3.11 slim (menor imagem, sem CUDA necessário)

FROM python:3.11-slim

# Metadados
LABEL maintainer="medbot@saudeintegral.com.br"
LABEL description="MedBot — FAQ Inteligente para Clínicas com pipeline RAG"
LABEL version="1.0.0"

# Variáveis de ambiente
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Instala dependências do sistema (necessárias para pdfplumber e lxml)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    libpoppler-cpp-dev \
    && rm -rf /var/lib/apt/lists/*

# Copia e instala dependências Python
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copia código-fonte
COPY . .

# Cria diretórios necessários
RUN mkdir -p chroma_db data/sample_docs

# Porta padrão (API FastAPI)
EXPOSE 8000
# Porta Streamlit
EXPOSE 8501

# Healthcheck
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
  CMD curl -f http://localhost:8000/health || exit 1

# Comando padrão: API FastAPI
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
