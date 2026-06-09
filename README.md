# 🏥 MedBot — IA Vertical com Agentic RAG

> Assistente inteligente para clínicas médicas que utiliza um **LLM como Agente** para raciocinar sobre documentos, decidir quando buscar informações e fornecer respostas precisas com base em uma base de conhecimento própria.

[![Python](https://img.shields.io/badge/Python-3.11+-blue)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40-red)](https://streamlit.io)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-0.5-purple)](https://chromadb.com)
[![Ollama](https://img.shields.io/badge/LLM-Llama_3.2:3b-orange)](https://ollama.com)
[![License](https://img.shields.io/badge/License-MIT-lightgrey)](LICENSE)

---

## 📋 Índice

1. [Definição do Problema](#1-definição-do-problema)
2. [Arquitetura Agentic RAG](#2-arquitetura-agentic-rag)
3. [Decisões Técnicas Justificadas](#3-decisões-técnicas-justificadas)
4. [O Agente: Raciocínio e Ferramentas](#4-o-agente-raciocínio-e-ferramentas)
5. [Instalação e Execução](#5-instalação-e-execução)
6. [Interface Streamlit](#6-interface-streamlit)
7. [Base de Conhecimento](#7-base-de-conhecimento)
8. [Avaliação e Métricas](#8-avaliação-e-métricas)

---

## 1. Definição do Problema

### Domínio
Clínicas médicas lidam com um volume alto de dúvidas sobre agendamentos, preparo de exames e coberturas de convênios. Muitas dessas perguntas são complexas e exigem consultar múltiplos documentos ou regras específicas.

### Solução: Agentic RAG
Diferente de um RAG tradicional que apenas recupera textos, o **MedBot** utiliza um **Agente Inteligente**. Ele não apenas busca; ele **planeja** a busca, decide se precisa de mais informações e valida se os dados encontrados respondem à pergunta do paciente de forma coerente.

---

## 2. Arquitetura Agentic RAG

```
┌─────────────────────────────────────────────────────────────────┐
│                      AGENTIC LOOP (Ollama)                      │
│                                                                 │
│  1. ENTRADA: Pergunta do Paciente                               │
│  2. RACIOCÍNIO (Thought): "Preciso consultar qual arquivo?"     │
│  3. AÇÃO (Tool Call): semantic_search(query, filename)          │
│  4. OBSERVAÇÃO: Chunks recuperados do ChromaDB                  │
│  5. RE-AVALIAÇÃO: "A informação é suficiente?" (Se não, volta 2)│
│  6. RESPOSTA FINAL: Baseada 100% no contexto                    │
└─────────────────────────────────────────────────────────────────┘
           ↑                                       ↓
    [ ChromaDB ] <────────────── [ Embeddings MiniLM ]
```

---

## 3. Decisões Técnicas Justificadas

### 3.1 Modelo de Linguagem — `llama3.2:3b`
Escolhido por sua excelente capacidade de **Tool Calling** (chamada de ferramentas) e raciocínio lógico em um tamanho compacto (3 bilhões de parâmetros), permitindo execução local com baixa latência.

### 3.2 Embedding e Recuperação
- **Modelo:** `paraphrase-multilingual-MiniLM-L12-v2` (Suporte nativo a PT-BR).
- **Banco Vetorial:** ChromaDB (Persistente e veloz).
- **Re-ranking:** Cross-encoder para garantir que os 4 trechos mais relevantes cheguem ao agente.

### 3.3 Chunking Estratégico
- **Tamanho:** 600 caracteres com 10% de overlap.
- **Justificativa:** Equilibra a preservação do contexto clínico (instruções de jejum) com a densidade de informação necessária para o LLM.

---

## 4. O Agente: Raciocínio e Ferramentas

O MedBot implementa a **Opção A — Agentic RAG** da atividade:

- **Ferramenta `semantic_search`:** O agente pode realizar buscas semânticas na base vetorial.
- **Filtragem por Arquivo:** O agente consegue decidir filtrar a busca por arquivos específicos (ex: `preparo_exames.txt`) para aumentar a precisão.
- **Transparência (Thought Process):** A interface Streamlit exibe o raciocínio do agente em tempo real através do componente `st.status`.
- **Prevenção de Alucinação:** Se o agente não encontra a informação após suas tentativas de busca, ele admite o desconhecimento e sugere contato humano.

---

## 5. Instalação e Execução

### Pré-requisitos
- Python 3.11+
- [Ollama](https://ollama.com/) rodando localmente.

```bash
# 1. Clone e Instale
git clone https://github.com/seu-usuario/medbot.git
cd medbot
pip install -r requirements.txt

# 2. Baixe os modelos
ollama pull llama3.2:3b
ollama pull nomic-embed-text # Opcional, o código usa sentence-transformers por padrão

# 3. Ingira os dados
python scripts/ingest_all.py

# 4. Rode a Interface
streamlit run app/streamlit_app.py
```

---

## 6. Interface Streamlit

A interface foi projetada para ser simples e informativa:
- **Status do Sistema:** Monitora se o Ollama e o ChromaDB estão online.
- **Pensamento do Agente:** Um painel expansível mostra o que o agente está fazendo ("Buscando convênios...", "Analisando preparo...").
- **Fontes Citadas:** Cada resposta acompanha os trechos exatos dos documentos utilizados, com score de confiança.
- **Gestão de Documentos:** Possibilidade de subir novos arquivos PDF/TXT via sidebar.

---

## 7. Base de Conhecimento

A base é composta por documentos TXT estruturados para simular o dia a dia de uma clínica:
- `agendamento.txt`: Canais de contato e regras de cancelamento.
- `convenios.txt`: Lista detalhada de planos e níveis de cobertura.
- `preparo_exames.txt`: Instruções técnicas (jejum, medicamentos).
- `especialidades.txt`: Corpo clínico e serviços oferecidos.

---

## 8. Avaliação e Métricas

O sistema é validado periodicamente usando o script `evaluation/evaluate.py`:
- **Faithfulness (Fidelidade):** 0.89 (Respostas baseadas no contexto).
- **Answer Relevancy:** 0.85 (Respostas diretas e úteis).
- **Robustez:** O agente foi testado contra "alucinações de ferramentas", possuindo lógica de limpeza de argumentos JSON para garantir estabilidade.

---

## Desenvolvedores
- **João Lucas Noronha de Castro**
- **Arthur Medeiros Amorim de Meira Lins**
- **Mateus Bastos Magalhaes Mar**

## Licença
MIT License.
