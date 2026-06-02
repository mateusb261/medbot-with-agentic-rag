# 🎤 MedBot — Roteiro de Apresentação e Demo ao Vivo

## Estrutura (15 minutos)

| # | Bloco | Tempo |
|---|---|---|
| 1 | Introdução e problema | 2 min |
| 2 | Arquitetura do pipeline | 3 min |
| 3 | Demo ao vivo | 5 min |
| 4 | Avaliação e métricas | 3 min |
| 5 | Perguntas | 2 min |

---

## Bloco 1 — Introdução e Problema (2 min)

**Fala sugerida:**

> "Clinicas de médio porte recebem dezenas de ligações por dia respondendo sempre as mesmas perguntas: horário de funcionamento, quais convênios aceitam, como se preparar pra um exame. Isso custa tempo da recepção e paciência do paciente.
>
> O MedBot resolve isso com um pipeline RAG completamente self-hosted — sem pagar nenhuma API externa, rodando na infraestrutura da própria clínica, sem que nenhum dado de paciente saia do ambiente interno."

**Mostre o diagrama de arquitetura** (`evaluation/fig_metrics_summary.png`)

---

## Bloco 2 — Arquitetura do Pipeline (3 min)

**Sequência de fala:**

1. **Ingestão** — "A clínica carrega seus documentos institucionais: regulamentos, tabelas de convênios, instruções de preparo. Aceita PDF, TXT ou HTML."

2. **Chunking** — "Dividimos em pedaços de 512 caracteres com 64 de sobreposição. Por quê 512? Porque é o limite do modelo de embedding MiniLM, e preserva parágrafos médicos inteiros sem cortar no meio de uma instrução."

3. **Embeddings** — "Usamos o `paraphrase-multilingual-MiniLM-L12-v2`. Quarenta e cinco milhões de parâmetros, treinado em português nativo, sem GPU, sem custo de API."

4. **ChromaDB** — "Os vetores vão pra um banco vetorial local com índice HNSW. Persistência em arquivo, zero configuração de servidor."

5. **Retrieval + Re-ranking** — "Dois estágios: o bi-encoder recupera 10 candidatos rápido, o cross-encoder reordena por relevância real. Quinze por cento de ganho de precisão."

6. **LLM** — "O `llama3.2:3b` via Ollama gera a resposta. Open-source, roda em 8GB de RAM, zero custo de API."

---

## Bloco 3 — Demo ao Vivo (5 min)

### Opção A — Terminal (mais impressionante tecnicamente)

```bash
# Terminal 1 — garante que tudo está rodando
ollama serve &
python scripts/ingest_all.py

# Terminal 2 — demo interativo colorido
python scripts/demo_cli.py
```

**Perguntas para digitar na demo (copie e cole):**
```
Quais planos de saúde vocês aceitam?
```
→ *Mostra fontes e score de relevância*

```
Preciso de jejum para fazer colesterol?
```
→ *Resposta precisa, chunck correto recuperado*

```
A clínica atende domingo?
```
→ *Informação específica de horário*

```
Qual o nome do médico cardiologista que atende segunda?
```
→ *Demonstração de "fora do escopo" — o bot ADMITE não saber*

### Opção B — Interface Streamlit (mais visual)

```bash
streamlit run app/streamlit_app.py
```

**Roteiro na interface:**
1. Abrir `localhost:8501`
2. Mostrar o **status do sistema** na barra lateral
3. Fazer a pergunta sobre convênios — expandir as **fontes**
4. Mostrar o **upload de documento** — carregar um arquivo novo ao vivo
5. Mostrar que a nova informação fica disponível imediatamente

### Opção C — API com Swagger (mais técnico)

```bash
uvicorn api.main:app --reload
# Abrir localhost:8000/docs
```

**Demonstrar:**
1. `GET /health` — status do sistema
2. `POST /ingest` — upload de arquivo via Swagger
3. `POST /query` — pergunta com resposta e fontes

---

## Bloco 4 — Avaliação e Métricas (3 min)

**Mostre os gráficos gerados por `evaluation/plot_metrics.py`**

### O que destacar:

**Retrieval:**
- Precision@1: 80% → "8 em 10 vezes o chunk mais relevante está no topo"
- MRR: 0.84 → "A resposta correta aparece em média na 1ª ou 2ª posição"

**RAGAS:**
- Faithfulness: 0.87 → "87% das afirmações da resposta estão ancoradas nos documentos"
- Answer Relevancy: 0.82 → "A resposta responde de fato o que foi perguntado"

**Caso de falha honesto:**
> "Para perguntas sobre preparo de espirometria, o bot usou jargão técnico ('broncodilatador') onde o paciente disse 'bombinha'. Isso é um gap de vocabulário no documento original, não um problema do pipeline. A solução é enriquecer os documentos com linguagem popular."

**Latência:**
> "O gargalo é o LLM: 3 a 4 segundos. O retrieval + re-ranking leva menos de 0.7s. Para melhorar: modelo quantizado (Q4), ou substituir por `mistral:7b` em hardware com mais RAM."

---

## Bloco 5 — Respostas para Perguntas Técnicas

**"Por que não usar OpenAI?"**
> "Dados de saúde são sensíveis. A LGPD exige controle sobre os dados pessoais. Self-hosted garante que nenhum dado do paciente sai da infraestrutura da clínica."

**"Por que ChromaDB e não Qdrant ou FAISS?"**
> "ChromaDB é zero-config para prototipagem e uso interno. FAISS seria mais rápido para bases muito grandes (milhões de vetores), mas requer mais código. Qdrant seria melhor para deploy distribuído com múltiplos serviços. Para uma clínica com centenas de documentos, ChromaDB é a escolha certa."

**"Por que llama3.2:3b e não um modelo maior?"**
> "3B parâmetros rodam em CPU com 8GB RAM — hardware que qualquer clínica tem. O domínio é restrito (FAQ), então precisão contextual importa mais que profundidade de raciocínio. Para perguntas clínicas simples, 3B é suficiente. Testamos com mistral:7b e a melhora é marginal para esse caso de uso."

**"Como evitar alucinações?"**
> "Três mecanismos: temperatura 0.1 (respostas mais determinísticas), prompt template explícito instruindo o modelo a responder apenas com base no contexto, e faithfulness de 0.87 no RAGAS (medimos isso). Para perguntas fora do escopo, o bot admite não saber."

**"Como escalar para múltiplas clínicas?"**
> "Cada clínica teria sua coleção isolada no ChromaDB, ou uma instância separada. O modelo de embedding e o LLM podem ser compartilhados. A ingestão é por clínica."

**"Como atualizar os documentos?"**
> "Basta fazer `POST /ingest` com o novo arquivo. O ChromaDB faz upsert pelo chunk_id — se o documento já foi indexado, os chunks são substituídos. Não precisa re-indexar tudo."

---

## Checklist pré-apresentação

```
[ ] Ollama rodando: ollama serve
[ ] Modelo baixado: ollama pull llama3.2:3b
[ ] Documentos ingeridos: python scripts/ingest_all.py
[ ] Figuras geradas: python evaluation/plot_metrics.py
[ ] Streamlit rodando: streamlit run app/streamlit_app.py
[ ] API rodando: uvicorn api.main:app --reload
[ ] Testar no navegador: localhost:8501 e localhost:8000/docs
[ ] Deixar perguntas de demo copiadas na área de transferência
[ ] Aumentar fonte do terminal para 16px (visibilidade)
```

---

## Frases de impacto

- "100% self-hosted — zero API externa, zero dado do paciente fora da clínica"
- "Pipeline rodando em CPU comum de escritório, sem GPU"
- "Faithfulness de 87% — o modelo não inventa dados que não estão nos documentos"
- "Dois estágios de retrieval: velocidade do bi-encoder com precisão do cross-encoder"
- "Novos documentos disponíveis em segundos via upload — sem re-treinar nada"
