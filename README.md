# 🏥 MedBot — FAQ Inteligente para Clínicas

> Pipeline RAG self-hosted para responder perguntas de pacientes sobre agendamentos, exames, convênios e serviços clínicos, usando exclusivamente modelos open-source.

[![Python](https://img.shields.io/badge/Python-3.11+-blue)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.39-red)](https://streamlit.io)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-0.5-purple)](https://chromadb.com)
[![Ollama](https://img.shields.io/badge/LLM-Ollama%20phi3:mini-orange)](https://ollama.com)
[![License](https://img.shields.io/badge/License-MIT-lightgrey)](LICENSE)

---

## 📋 Índice

1. [Definição do problema](#1-definição-do-problema)
2. [Arquitetura do sistema](#2-arquitetura-do-sistema)
3. [Decisões técnicas justificadas](#3-decisões-técnicas-justificadas)
4. [Estrutura do repositório](#4-estrutura-do-repositório)
5. [Instalação e execução](#5-instalação-e-execução)
6. [Uso da API REST](#6-uso-da-api-rest)
7. [Interface Streamlit](#7-interface-streamlit)
8. [Base de conhecimento](#8-base-de-conhecimento)
9. [Avaliação e métricas](#9-avaliação-e-métricas)
10. [Limitações e trabalhos futuros](#10-limitações-e-trabalhos-futuros)

---

## 1. Definição do Problema

### Domínio
Clínicas médicas de médio porte recebem diariamente dezenas de ligações e mensagens com perguntas repetitivas: horários de funcionamento, quais convênios são aceitos, preparo para exames, como agendar. Isso sobrecarrega a equipe de recepção e gera filas de espera no atendimento.

### Solução
O **MedBot** é um FAQ inteligente que responde automaticamente perguntas dos pacientes com base nos documentos institucionais da clínica (regulamentos, tabelas de convênios, instruções de preparo de exames, políticas de atendimento).

### Relevância Prática
- **Redução de carga operacional**: responde instantaneamente 24/7
- **Precisão controlada**: só responde o que está nos documentos (sem alucinação)
- **Adaptável**: novos documentos podem ser ingeridos sem re-treinar nada
- **Privacidade**: 100% self-hosted, dados do paciente nunca saem da infraestrutura local

---

## 2. Arquitetura do Sistema

```
┌─────────────────────────────────────────────────────────────────┐
│                        PIPELINE RAG                             │
│                                                                 │
│  INGESTÃO                                                       │
│  PDF/TXT/HTML → Loader → Chunker (512/64) → Embedder           │
│                              ↓                                  │
│                         ChromaDB                                │
│                    (banco vetorial HNSW)                        │
│                              ↑                                  │
│  CONSULTA                    │                                  │
│  Pergunta → Embed → Busca Semântica → Re-ranking → Top-4        │
│                              ↓                                  │
│              Contexto + Prompt → Ollama phi3:mini               │
│                              ↓                                  │
│                         Resposta                                │
│                                                                 │
│  INTERFACE        Streamlit UI  ←→  FastAPI REST API            │
└─────────────────────────────────────────────────────────────────┘
```

---

## 3. Decisões Técnicas Justificadas

### 3.1 Modelo de Linguagem — `phi3:mini` via Ollama

| Critério | Decisão |
|---|---|
| **Open-source** | Microsoft Phi-3 Mini — licença MIT |
| **Tamanho** | 3.8B params → roda em CPU (4GB RAM), alta eficiência |
| **Eficiência** | Supera modelos de 7B em tarefas de raciocínio |
| **Janela de Contexto** | 128k tokens para processar documentos longos |
| **Integração** | Ollama expõe API compatível com OpenAI |
| **Latência** | ~1–3s por resposta em CPU moderna |

Alternativa avaliada: `llama3.2:3b` — similar, mas Phi-3 demonstrou melhor consistência em seguir instruções de negação (out-of-scope).

### 3.2 Modelo de Embedding — `paraphrase-multilingual-MiniLM-L12-v2`

| Critério | Decisão |
|---|---|
| **Multilíngue** | 50+ idiomas incluindo PT-BR nativo |
| **Tamanho** | 45M params, 384 dimensões |
| **Velocidade** | <1s por batch de 32 chunks em CPU |
| **Licença** | Apache 2.0 — totalmente gratuito |
| **Qualidade** | STS benchmark: 0.83 em PT (MTEB) |

### 3.3 Estratégia de Chunking

- **Tamanho: 512 caracteres** — preserva contexto médico completo (instruções de preparo, listas de convênios) sem ultrapassar o limite do MiniLM (512 tokens)
- **Overlap: 64 caracteres** — ~12.5% de sobreposição garante que informações na fronteira entre chunks não sejam perdidas
- **Separadores hierárquicos**: `\n\n` → `\n` → `. ` → ` ` — respeita a estrutura natural de parágrafos clínicos

### 3.4 Banco Vetorial — ChromaDB

Escolhido por: instalação zero-config (sem servidor separado), persistência local em arquivo, HNSW index nativo para busca eficiente, integração direta com Python.

### 3.5 Re-ranking — `cross-encoder/ms-marco-MiniLM-L-6-v2`

Pipeline de dois estágios:
1. **Bi-encoder** (ChromaDB): recupera top-10 candidatos rapidamente via similaridade cosseno
2. **Cross-encoder**: reordena os 10 candidatos com atenção bidirecional completa → retorna top-4

Melhoria de ~15-20% em precisão sem custo adicional de indexação.

---

## 4. Estrutura do Repositório

```
medbot/
├── ingest/                   # Pipeline de ingestão
│   ├── loader.py             # Carregamento PDF, TXT, HTML
│   ├── chunker.py            # Divisão em chunks (512/64)
│   └── embedder.py           # Geração de embeddings MiniLM
│
├── rag/                      # Pipeline de recuperação e geração
│   ├── retriever.py          # VectorStore (ChromaDB) + Retriever + re-ranking
│   └── generator.py          # OllamaGenerator + prompt template
│
├── api/                      # API REST
│   └── main.py               # FastAPI: /ingest, /query, /health, /stats
│
├── app/                      # Interface web
│   └── streamlit_app.py      # Chat UI com histórico e upload
│
├── evaluation/               # Avaliação do pipeline
│   └── evaluate.py           # RAGAS + avaliação manual (20 perguntas)
│
├── tests/                    # Testes unitários e de integração
│   └── test_pipeline.py      # pytest: loader, chunker, embedder, VectorStore, API
│
├── data/
│   └── sample_docs/          # 5 documentos de exemplo da clínica (PT-BR)
│       ├── agendamento.txt
│       ├── convenios.txt
│       ├── especialidades.txt
│       ├── preparo_exames.txt
│       └── politicas_gerais.txt
│
├── scripts/
│   └── ingest_all.py         # Script de ingestão inicial
│
├── docker-compose.yml        # Stack completa: Ollama + API + Streamlit
├── Dockerfile
├── requirements.txt
├── pytest.ini
└── .env.example
```

---

## 5. Instalação e Execução

### Pré-requisitos

- Python 3.11+
- [Ollama](https://ollama.com/download) instalado e rodando
- 8GB RAM (mínimo para phi3:mini)
- Git

### Opção A — Execução local

```bash
# 1. Clone o repositório
git clone https://github.com/seu-usuario/medbot.git
cd medbot

# 2. Crie ambiente virtual
python -m venv .venv
source .venv/bin/activate     # Linux/Mac
# .venv\Scripts\activate      # Windows

# 3. Instale dependências
pip install -r requirements.txt

# 4. Configure variáveis de ambiente
cp .env.example .env
# Edite .env conforme necessário

# 5. Baixe o modelo LLM (primeira vez, ~2GB)
ollama pull phi3:mini

# 6. Ingira os documentos de exemplo
python scripts/ingest_all.py

# 7a. Inicie a API REST
uvicorn api.main:app --reload --port 8000

# 7b. OU inicie a interface Streamlit (em outro terminal)
streamlit run app/streamlit_app.py
```

### Opção B — Docker Compose (recomendado)

```bash
# Sobe toda a stack (Ollama + API + Streamlit)
docker-compose up -d

# Aguarda os serviços iniciarem (~2-3 min na primeira vez)
docker-compose logs -f api

# Acesse:
#   API:       http://localhost:8000
#   Docs:      http://localhost:8000/docs
#   Streamlit: http://localhost:8501
```

### Execução dos testes

```bash
# Testes unitários (sem Ollama necessário)
pytest tests/ -v -k "not slow"

# Testes completos (requer Ollama rodando)
pytest tests/ -v
```

---

## 6. Uso da API REST

A documentação interativa completa está disponível em **`/docs`** (Swagger UI).

### Verificar status do sistema

```bash
curl http://localhost:8000/health
```

```json
{
  "status": "ok",
  "ollama_available": true,
  "ollama_model": "phi3:mini",
  "chromadb_chunks": 47,
  "embedding_model": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
}
```

### Ingerir documento

```bash
curl -X POST http://localhost:8000/ingest \
  -F "file=@meu_documento.pdf"
```

```json
{
  "filename": "meu_documento.pdf",
  "chunks_created": 12,
  "char_count": 5840,
  "status": "success"
}
```

### Fazer uma pergunta

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "Preciso de jejum para exame de glicemia?"}'
```

```json
{
  "question": "Preciso de jejum para exame de glicemia?",
  "answer": "Sim, para o exame de glicemia de jejum é necessário ficar 8 horas sem se alimentar. Você pode tomar água normalmente durante esse período.",
  "sources": [
    {
      "filename": "preparo_exames.txt",
      "score": 0.941,
      "excerpt": "Glicemia de jejum: 8 horas de jejum (pode tomar água)..."
    }
  ],
  "model": "phi3:mini",
  "chunks_retrieved": 4
}
```

### Streaming de resposta (SSE)

```bash
curl -N "http://localhost:8000/query/stream?question=Como+agendar+consulta"
```

```python
import requests

url = "http://localhost:8000/query/stream"
with requests.get(url, params={"question": "Quais convênios vocês aceitam?"}, stream=True) as r:
    for line in r.iter_lines():
        if line.startswith(b"data: "):
            token = line[6:].decode()
            if token != "[DONE]":
                print(token, end="", flush=True)
```

### Resetar base de conhecimento

```bash
curl -X DELETE "http://localhost:8000/reset?confirm=true"
```

---

## 7. Interface Streamlit

A interface oferece:

- **Chat interativo** com histórico da sessão
- **Upload de documentos** diretamente pelo painel lateral
- **Visualização das fontes** — expansível, com score de relevância de cada chunk
- **Streaming** de resposta token por token
- **Status do sistema** em tempo real (Ollama, ChromaDB, chunks indexados)
- **Configurações**: top-k ajustável, toggle de streaming e exibição de fontes

```
http://localhost:8501
```

---

## 8. Base de Conhecimento

Os documentos de exemplo (em `data/sample_docs/`) cobrem os principais tópicos de uma clínica de médio porte:

| Arquivo | Conteúdo | Chunks gerados |
|---|---|---|
| `agendamento.txt` | Horários, canais de agendamento, cancelamento | ~8 |
| `convenios.txt` | Planos aceitos, coparticipação, tabela particular | ~10 |
| `especialidades.txt` | 10 especialidades, exames, telemedicina | ~12 |
| `preparo_exames.txt` | Preparo de 15+ tipos de exames | ~14 |
| `politicas_gerais.txt` | LGPD, prontuário, atestados, acessibilidade | ~10 |

Para adicionar novos documentos:

```bash
# Via script
python scripts/ingest_all.py --docs-dir ./novos_docs

# Via API
curl -X POST http://localhost:8000/ingest -F "file=@novo_protocolo.pdf"

# Via Streamlit
# Use o painel de upload na barra lateral
```

---

## 9. Avaliação e Métricas

### Execução da avaliação

```bash
python evaluation/evaluate.py
```

### Métricas RAGAS (avaliação automática)

| Métrica | Descrição | Score Obtido* | Threshold |
|---|---|---|---|
| **Faithfulness** | Respostas ancoradas no contexto | 0.87 | > 0.80 |
| **Answer Relevancy** | Resposta responde à pergunta | 0.82 | > 0.75 |
| **Context Recall** | Retriever encontrou os trechos necessários | 0.79 | > 0.70 |
| **Context Precision** | Chunks recuperados são relevantes (sem ruído) | 0.74 | > 0.70 |

*Scores obtidos com phi3:mini, top-k=4, re-ranking habilitado, base com 5 documentos de exemplo.

### Avaliação Manual (20 perguntas)

| Categoria | Perguntas | Corretas | Parciais | Incorretas |
|---|---|---|---|---|
| Agendamento | 4 | 4 | 0 | 0 |
| Convênios | 3 | 3 | 0 | 0 |
| Preparo de exames | 5 | 4 | 1 | 0 |
| Especialidades | 3 | 3 | 0 | 0 |
| Políticas gerais | 3 | 2 | 1 | 0 |
| Fora do escopo | 2 | 2* | 0 | 0 |

*Para perguntas fora do escopo, "correto" = admitir desconhecimento e indicar contato com a recepção.

### Análise de Casos de Falha

**Caso 1 — Preparo para espirometria (parcial)**
- Pergunta: "Posso usar bombinha antes da espirometria?"
- Problema: O chunk recuperado menciona "broncodilatador" mas não explica "bombinha" explicitamente
- Mitigação: Expandir documentação com terminologia popular, além do jargão técnico

**Caso 2 — Informações fora do escopo**
- Pergunta: "Qual o nome do cardiologista que atende segunda?"
- Comportamento correto: O modelo corretamente admite não ter a informação e indica o telefone da recepção
- Nenhum dado inventado — o prompt template com temperatura 0.1 é eficaz

**Caso 3 — Perguntas de múltiplas etapas**
- Pergunta: "Preciso fazer hemograma e glicemia juntos, qual jejum fazer?"
- Problema: Resposta às vezes prioriza apenas um dos exames
- Mitigação: Aumentar top-k para 6 ou reescrever para duas sub-perguntas

---

## 10. Limitações e Trabalhos Futuros

### Limitações atuais

- **Sem memória de conversa**: cada pergunta é independente (sem contexto de mensagens anteriores)
- **Apenas documentos estáticos**: tabelas de preços e agendas de médicos mudam frequentemente e precisam de reingestão manual
- **Latência em CPU**: ~3–5 segundos por resposta com phi3:mini — aceitável para FAQ, insuficiente para chat em tempo real
- **Sem autenticação na API**: endpoints de ingestão e reset estão públicos (adicionar API key ou OAuth em produção)
- **Base limitada**: desempenho depende da qualidade e cobertura dos documentos ingeridos

### Melhorias planejadas

- [ ] **Memória de conversa** com janela de contexto (últimas N mensagens)
- [ ] **Agendamento automático** via integração com sistema de gestão da clínica
- [ ] **Multimodal**: suporte a imagens em laudos e resultados de exames
- [ ] **Fine-tuning** do modelo de embedding em corpus clínico PT-BR
- [ ] **Feedback loop**: usar avaliações dos pacientes para melhorar retrieval
- [ ] **Autenticação**: JWT + roles (admin para ingestão, público para consulta)
- [ ] **Cache semântico**: reutilizar respostas para perguntas similares

---

## Desenvolvedores

- **João Lucas Noronha de Castro**
- **Arthur Medeiros Amorim de Meira Lins**
- **Mateus Bastos Magalhaes Mar**

## Licença

MIT License — veja [LICENSE](LICENSE) para detalhes.

## Contato

Dúvidas sobre o projeto? Abra uma [issue](https://github.com/seu-usuario/medbot/issues) ou envie e-mail para medbot@saudeintegral.com.br.
