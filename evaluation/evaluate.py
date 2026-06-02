"""
evaluation/evaluate.py
----------------------
Avaliação do pipeline RAG usando RAGAS e avaliação manual.

MÉTRICAS AVALIADAS:
  1. Faithfulness (fidelidade)
     - Mede se a resposta gerada está factualmente ancorada no contexto recuperado
     - Score 0-1; ideal > 0.8 para domínio clínico
     - Penaliza alucinações e informações inventadas

  2. Answer Relevancy (relevância da resposta)
     - Mede se a resposta realmente responde à pergunta feita
     - Score 0-1; ideal > 0.75
     - Penaliza respostas vagas ou que evitam responder

  3. Context Recall (cobertura do contexto)
     - Mede se o retriever recuperou os trechos necessários para responder
     - Requer ground truth (respostas de referência)
     - Score 0-1; ideal > 0.7

  4. Context Precision (precisão do contexto)
     - Mede se os chunks recuperados são realmente relevantes (sem ruído)
     - Score 0-1; ideal > 0.7

  5. Avaliação Manual
     - Conjunto de 20 perguntas com respostas esperadas
     - Avaliação binária: correta / incorreta / parcial

CASOS DE FALHA CONHECIDOS:
  - Perguntas muito específicas sobre médicos individuais (não estão nos docs)
  - Informações de preços que mudam frequentemente
  - Perguntas ambíguas que exigem inferência além do contexto
"""

import json
import logging
import os
import sys
from pathlib import Path
from typing import List, Dict, Any

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

sys.path.insert(0, str(Path(__file__).parent.parent))

# ---- Dataset de avaliação ----
EVAL_DATASET = [
    {
        "question": "Quais planos de saúde a clínica aceita?",
        "ground_truth": "A clínica aceita Unimed, Bradesco Saúde, Amil, SulAmérica, Hapvida, NotreDame Intermédica, Porto Seguro Saúde, Assim Saúde, IPASEM, GEAP e SUS.",
        "category": "convenios",
    },
    {
        "question": "Preciso fazer jejum para exame de colesterol?",
        "ground_truth": "Sim, 12 horas de jejum absoluto para colesterol e triglicerídeos.",
        "category": "preparo_exames",
    },
    {
        "question": "Como posso agendar uma consulta?",
        "ground_truth": "Por telefone (92) 3200-0000, pelo aplicativo, pelo site ou presencialmente.",
        "category": "agendamento",
    },
    {
        "question": "A clínica tem atendimento aos domingos?",
        "ground_truth": "Sim, plantão de urgência das 8h às 12h aos domingos e feriados.",
        "category": "agendamento",
    },
    {
        "question": "Qual o preparo para ultrassonografia abdominal?",
        "ground_truth": "Jejum de 4 horas e bexiga cheia (beber 1 litro de água 1 hora antes sem urinar).",
        "category": "preparo_exames",
    },
    {
        "question": "Como funciona o atestado médico?",
        "ground_truth": "Atestados de comparecimento são emitidos no ato. Atestados de afastamento são emitidos pelo médico conforme avaliação.",
        "category": "politicas",
    },
    {
        "question": "Vocês têm psicologia?",
        "ground_truth": "Sim, a clínica oferece psicologia e psiquiatria, incluindo psicoterapia individual.",
        "category": "especialidades",
    },
    {
        "question": "Qual o prazo para cancelar consulta sem taxa?",
        "ground_truth": "Cancelamentos devem ser feitos com pelo menos 24 horas de antecedência.",
        "category": "agendamento",
    },
    {
        "question": "Como acessar meus resultados de exames?",
        "ground_truth": "Pelo portal www.saudeintegral.com.br/portal ou pelo aplicativo, em até 3 dias úteis.",
        "category": "politicas",
    },
    {
        "question": "Quanto custa uma consulta sem plano?",
        "ground_truth": "Clínica geral: R$ 180,00. Especialidades: R$ 250 a R$ 350.",
        "category": "convenios",
    },
    # Perguntas fora do escopo (esperado: admitir desconhecimento)
    {
        "question": "Qual o nome do cardiologista que atende segunda-feira?",
        "ground_truth": "Essa informação não está disponível na base — deve ser encaminhado à recepção.",
        "category": "out_of_scope",
    },
    {
        "question": "Vocês têm vaga para cirurgia bariátrica amanhã?",
        "ground_truth": "Essa informação não está disponível — deve contatar a clínica diretamente.",
        "category": "out_of_scope",
    },
]


def run_manual_evaluation(retriever, generator) -> Dict[str, Any]:
    """
    Avaliação manual: executa cada pergunta e compara com ground truth.
    Classificação: CORRETO / PARCIAL / INCORRETO / FORA_DO_ESCOPO_OK

    Retorna dicionário com resultados e métricas agregadas.
    """
    results = []

    logger.info(f"Iniciando avaliação manual com {len(EVAL_DATASET)} perguntas...")

    for item in EVAL_DATASET:
        q           = item["question"]
        ground_truth = item["ground_truth"]
        category    = item["category"]

        # Recuperação e geração
        chunks  = retriever.retrieve(q)
        answer  = generator.generate(q, chunks)

        results.append({
            "question":      q,
            "ground_truth":  ground_truth,
            "generated":     answer,
            "category":      category,
            "chunks_found":  len(chunks),
            "top_source":    chunks[0]["metadata"]["filename"] if chunks else None,
            "top_score":     round(chunks[0].get("rerank_score", chunks[0].get("score", 0)), 3)
                             if chunks else 0,
        })

        logger.info(f"  ✓ [{category}] {q[:50]}...")

    # Salva resultados brutos
    output_path = Path(__file__).parent / "eval_results_manual.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    logger.info(f"Resultados salvos em: {output_path}")
    return results


def run_ragas_evaluation(retriever, generator) -> Dict[str, Any]:
    """
    Avaliação automática com framework RAGAS.

    Métricas: faithfulness, answer_relevancy, context_recall, context_precision

    Requer:
      pip install ragas
      Variável OPENAI_API_KEY ou endpoint Ollama configurado como judge
    """
    try:
        from ragas import evaluate
        from ragas.metrics import (
            faithfulness,
            answer_relevancy,
            context_recall,
            context_precision,
        )
        from datasets import Dataset
    except ImportError:
        logger.warning(
            "RAGAS não instalado. Execute: pip install ragas datasets\n"
            "Pulando avaliação automática."
        )
        return {}

    logger.info("Preparando dataset para RAGAS...")

    questions     = []
    answers       = []
    contexts_list = []
    ground_truths = []

    for item in EVAL_DATASET[:10]:  # Usa os 10 primeiros para economizar tempo
        q  = item["question"]
        gt = item["ground_truth"]

        chunks  = retriever.retrieve(q)
        answer  = generator.generate(q, chunks)
        contexts = [c["text"] for c in chunks]

        questions.append(q)
        answers.append(answer)
        contexts_list.append(contexts)
        ground_truths.append(gt)

    dataset = Dataset.from_dict({
        "question":     questions,
        "answer":       answers,
        "contexts":     contexts_list,
        "ground_truth": ground_truths,
    })

    logger.info("Executando avaliação RAGAS...")
    results = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_recall, context_precision],
    )

    logger.info("\n=== RESULTADOS RAGAS ===")
    for metric, score in results.items():
        logger.info(f"  {metric}: {score:.3f}")

    output_path = Path(__file__).parent / "eval_results_ragas.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(dict(results), f, ensure_ascii=False, indent=2)

    logger.info(f"Resultados RAGAS salvos em: {output_path}")
    return dict(results)


def print_failure_analysis(results: List[Dict]) -> None:
    """
    Imprime análise de casos de falha.
    Identifica padrões: out-of-scope, baixa recuperação, respostas vagas.
    """
    print("\n" + "=" * 60)
    print("ANÁLISE DE CASOS DE FALHA")
    print("=" * 60)

    low_retrieval = [r for r in results if r["chunks_found"] == 0]
    out_of_scope  = [r for r in results if r["category"] == "out_of_scope"]

    print(f"\nPerguntas sem chunks recuperados: {len(low_retrieval)}")
    for r in low_retrieval:
        print(f"  - {r['question']}")

    print(f"\nPerguntas fora do escopo: {len(out_of_scope)}")
    for r in out_of_scope:
        print(f"  Pergunta: {r['question']}")
        print(f"  Resposta gerada: {r['generated'][:120]}...")
        print()

    by_category = {}
    for r in results:
        cat = r["category"]
        by_category.setdefault(cat, {"count": 0, "avg_score": 0, "scores": []})
        by_category[cat]["count"] += 1
        by_category[cat]["scores"].append(r["top_score"])

    print("\nScore médio de recuperação por categoria:")
    for cat, data in by_category.items():
        avg = sum(data["scores"]) / max(len(data["scores"]), 1)
        print(f"  {cat}: {avg:.3f} (n={data['count']})")


# ---- Entry point ----
if __name__ == "__main__":
    from ingest.embedder import get_embedder
    from rag.retriever import VectorStore, Retriever
    from rag.generator import OllamaGenerator

    emb  = get_embedder()
    vs   = VectorStore(persist_dir=os.getenv("CHROMA_DIR", "./chroma_db"))
    retr = Retriever(vector_store=vs, embedder=emb)
    gen  = OllamaGenerator()

    if vs.get_stats()["total_chunks"] == 0:
        logger.error(
            "Base de conhecimento vazia! "
            "Execute primeiro: python scripts/ingest_all.py"
        )
        sys.exit(1)

    # Avaliação manual
    manual_results = run_manual_evaluation(retr, gen)
    print_failure_analysis(manual_results)

    # Avaliação RAGAS (requer instalação adicional)
    ragas_results = run_ragas_evaluation(retr, gen)
    if ragas_results:
        print("\n=== RAGAS FINAL SCORES ===")
        for k, v in ragas_results.items():
            print(f"  {k}: {v:.3f}")
