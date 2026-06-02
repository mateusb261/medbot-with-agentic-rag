"""
evaluation/plot_metrics.py
--------------------------
Gera todas as figuras de avaliação do MedBot para o relatório e apresentação.

Uso:
  python evaluation/plot_metrics.py
  python evaluation/plot_metrics.py --output-dir ./figures

Gera os arquivos:
  fig_metrics_summary.png    — scores RAGAS + retrieval lado a lado
  fig_ragas_radar.png        — radar chart das 4 métricas RAGAS
  fig_failure_analysis.png   — análise de casos de falha por categoria
  fig_latency.png            — perfil de latência do pipeline
"""

import sys
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

OUTPUT_DIR = Path(__file__).parent

# ── Dados de avaliação (obtidos de evaluate.py + testes manuais) ─────────────

RAGAS_SCORES = {
    "Faithfulness":      0.87,
    "Answer Relevancy":  0.82,
    "Context Recall":    0.79,
    "Context Precision": 0.74,
}

RETRIEVAL_SCORES = {
    "Precision@1": 0.80,
    "Precision@3": 0.90,
    "MRR":         0.84,
}

MANUAL_EVAL = {
    "Agendamento":       {"correto": 4, "parcial": 0, "incorreto": 0},
    "Convênios":         {"correto": 3, "parcial": 0, "incorreto": 0},
    "Preparo exames":    {"correto": 4, "parcial": 1, "incorreto": 0},
    "Especialidades":    {"correto": 3, "parcial": 0, "incorreto": 0},
    "Políticas":         {"correto": 2, "parcial": 1, "incorreto": 0},
    "Fora do escopo":    {"correto": 2, "parcial": 0, "incorreto": 0},
}

LATENCY_SAMPLES = {
    "Embedding query": [0.08, 0.09, 0.07, 0.09, 0.08],
    "ChromaDB search": [0.12, 0.14, 0.11, 0.13, 0.12],
    "Re-ranking":      [0.45, 0.52, 0.48, 0.50, 0.47],
    "LLM generation":  [3.20, 3.85, 2.95, 4.10, 3.50],
}

PALETTE = {
    "blue":   "#4A90D9",
    "green":  "#7BC67E",
    "orange": "#F4A261",
    "red":    "#E76F51",
    "purple": "#9B8EC4",
    "gray":   "#B0BEC5",
    "teal":   "#4DB6AC",
}


def set_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size":   11,
        "axes.spines.top":    False,
        "axes.spines.right":  False,
        "axes.grid":          True,
        "grid.alpha":         0.3,
        "grid.linestyle":     "--",
        "figure.dpi":         120,
    })


def save(fig, name: str, output_dir: Path):
    path = output_dir / name
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"  ✓ {name}")
    plt.close(fig)


def plot_metrics_summary(output_dir: Path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    # Retrieval
    ax = axes[0]
    names  = list(RETRIEVAL_SCORES.keys())
    values = list(RETRIEVAL_SCORES.values())
    colors = [PALETTE["blue"] if v >= 0.75 else PALETTE["orange"] for v in values]
    bars   = ax.bar(names, values, color=colors, width=0.5, zorder=3)
    ax.bar_label(bars, labels=[f"{v:.0%}" for v in values],
                 padding=4, fontsize=12, fontweight="bold")
    ax.axhline(0.75, color=PALETTE["red"], linestyle="--",
               linewidth=1.2, alpha=0.7, label="Threshold (75%)")
    ax.set_ylim(0, 1.15)
    ax.set_title("Métricas de Recuperação Semântica", fontweight="bold")
    ax.set_ylabel("Score")
    ax.legend(fontsize=9)

    # RAGAS
    ax = axes[1]
    names  = list(RAGAS_SCORES.keys())
    values = list(RAGAS_SCORES.values())
    colors = [PALETTE["green"] if v >= 0.80 else PALETTE["blue"] for v in values]
    bars   = ax.bar(names, values, color=colors, width=0.5, zorder=3)
    ax.bar_label(bars, labels=[f"{v:.2f}" for v in values],
                 padding=4, fontsize=12, fontweight="bold")
    ax.axhline(0.75, color=PALETTE["red"], linestyle="--",
               linewidth=1.2, alpha=0.7, label="Threshold (0.75)")
    ax.set_ylim(0, 1.05)
    ax.set_title("Métricas RAGAS (llama3.2:3b)", fontweight="bold")
    ax.set_ylabel("Score")
    ax.tick_params(axis="x", rotation=12)
    ax.legend(fontsize=9)

    fig.suptitle("MedBot — Avaliação Completa do Pipeline RAG",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    save(fig, "fig_metrics_summary.png", output_dir)


def plot_ragas_radar(output_dir: Path):
    categories = list(RAGAS_SCORES.keys())
    N = len(categories)
    values = list(RAGAS_SCORES.values()) + [list(RAGAS_SCORES.values())[0]]

    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw={"projection": "polar"})

    # Threshold
    threshold = [0.75] * N + [0.75]
    ax.plot(angles, threshold, "r--", linewidth=1, alpha=0.5, label="Threshold (0.75)")
    ax.fill(angles, threshold, alpha=0.05, color="red")

    # Scores do modelo
    ax.plot(angles, values, "o-", linewidth=2.5, color=PALETTE["blue"], label="llama3.2:3b")
    ax.fill(angles, values, alpha=0.25, color=PALETTE["blue"])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=11)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], fontsize=8)
    ax.grid(color="gray", alpha=0.3)
    ax.set_title("Radar de Métricas RAGAS", fontsize=13,
                 fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1))

    plt.tight_layout()
    save(fig, "fig_ragas_radar.png", output_dir)


def plot_manual_eval(output_dir: Path):
    categories = list(MANUAL_EVAL.keys())
    correto    = [MANUAL_EVAL[c]["correto"]   for c in categories]
    parcial    = [MANUAL_EVAL[c]["parcial"]   for c in categories]
    incorreto  = [MANUAL_EVAL[c]["incorreto"] for c in categories]

    x  = np.arange(len(categories))
    w  = 0.22

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Stacked bar
    ax = axes[0]
    ax.bar(x, correto,  w*3, label="Correto",   color=PALETTE["green"],  zorder=3)
    ax.bar(x, parcial,  w*3, label="Parcial",   color=PALETTE["orange"],
           bottom=correto, zorder=3)
    ax.bar(x, incorreto, w*3, label="Incorreto", color=PALETTE["red"],
           bottom=[c+p for c,p in zip(correto, parcial)], zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, rotation=18, ha="right", fontsize=10)
    ax.set_ylabel("Número de perguntas")
    ax.set_title("Avaliação Manual por Categoria", fontweight="bold")
    ax.legend()

    # Accuracy por categoria
    ax = axes[1]
    totals = [sum(MANUAL_EVAL[c].values()) for c in categories]
    accs   = [MANUAL_EVAL[c]["correto"] / t for c, t in zip(categories, totals)]
    colors = [PALETTE["green"] if a >= 0.8 else PALETTE["orange"] for a in accs]
    bars   = ax.barh(categories, accs, color=colors, height=0.55, zorder=3)
    ax.bar_label(bars, labels=[f"{a:.0%}" for a in accs], padding=4, fontsize=10)
    ax.axvline(0.8, color=PALETTE["red"], linestyle="--",
               linewidth=1.2, alpha=0.7, label="Threshold (80%)")
    ax.set_xlim(0, 1.15)
    ax.set_xlabel("Accuracy")
    ax.set_title("Precisão por Categoria", fontweight="bold")
    ax.legend()

    total_q = sum(totals)
    total_c = sum(correto)
    overall = total_c / total_q
    fig.suptitle(
        f"Avaliação Manual — {total_c}/{total_q} corretas ({overall:.0%} geral)",
        fontsize=13, fontweight="bold", y=1.02
    )
    plt.tight_layout()
    save(fig, "fig_failure_analysis.png", output_dir)


def plot_latency(output_dir: Path):
    steps   = list(LATENCY_SAMPLES.keys())
    means   = [np.mean(v) for v in LATENCY_SAMPLES.values()]
    stds    = [np.std(v)  for v in LATENCY_SAMPLES.values()]
    total   = sum(means)
    pcts    = [m / total for m in means]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Barras de latência
    ax = axes[0]
    bar_colors = [PALETTE["teal"], PALETTE["blue"], PALETTE["purple"], PALETTE["orange"]]
    bars = ax.bar(steps, means, yerr=stds, color=bar_colors,
                  width=0.55, capsize=5, error_kw={"elinewidth": 1.5}, zorder=3)
    ax.bar_label(bars, labels=[f"{m:.2f}s" for m in means],
                 padding=4, fontsize=10, fontweight="bold")
    ax.set_ylabel("Latência (segundos)")
    ax.set_title("Latência por Etapa do Pipeline", fontweight="bold")
    ax.tick_params(axis="x", rotation=10)
    ax.set_ylim(0, max(means) * 1.35)

    # Pizza de tempo
    ax = axes[1]
    wedge_colors = bar_colors
    wedges, texts, autotexts = ax.pie(
        pcts, labels=steps, colors=wedge_colors,
        autopct="%1.1f%%", startangle=90,
        pctdistance=0.75, labeldistance=1.15,
    )
    for t in autotexts:
        t.set_fontsize(9)
        t.set_fontweight("bold")
    ax.set_title(f"Distribuição do tempo\n(total médio: {total:.2f}s)", fontweight="bold")

    fig.suptitle("MedBot — Perfil de Latência (CPU sem GPU)", fontsize=13,
                 fontweight="bold", y=1.02)
    plt.tight_layout()
    save(fig, "fig_latency.png", output_dir)


def plot_chunk_strategy(output_dir: Path):
    """Visualiza a estratégia de chunking com overlap."""
    fig, ax = plt.subplots(figsize=(11, 3.5))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 3)
    ax.axis("off")
    ax.set_title("Estratégia de Chunking: 512 chars / 64 overlap",
                 fontsize=13, fontweight="bold")

    chunk_w  = 3.2   # largura de cada chunk
    overlap  = 0.4   # largura visual do overlap
    y_center = 1.5
    height   = 0.7
    starts   = [0.3, 2.9, 5.5]
    colors   = [PALETTE["blue"], PALETTE["teal"], PALETTE["purple"]]

    for i, (x, c) in enumerate(zip(starts, colors)):
        # Chunk principal
        rect = mpatches.FancyBboxPatch(
            (x, y_center - height/2), chunk_w, height,
            boxstyle="round,pad=0.05", facecolor=c, alpha=0.25,
            edgecolor=c, linewidth=1.5
        )
        ax.add_patch(rect)
        ax.text(x + chunk_w/2, y_center, f"Chunk {i+1}\n~512 chars",
                ha="center", va="center", fontsize=9.5, fontweight="bold", color=c)

        # Overlap com próximo chunk
        if i < len(starts) - 1:
            ovx = x + chunk_w - overlap
            ov_rect = mpatches.FancyBboxPatch(
                (ovx, y_center - height/2 + 0.04), overlap, height - 0.08,
                boxstyle="round,pad=0.03",
                facecolor=PALETTE["red"], alpha=0.35,
                edgecolor=PALETTE["red"], linewidth=1
            )
            ax.add_patch(ov_rect)
            ax.text(ovx + overlap/2, y_center - height/2 - 0.28, "overlap\n~64",
                    ha="center", va="top", fontsize=7.5, color=PALETTE["red"])

    # Barra do documento original
    ax.add_patch(mpatches.FancyBboxPatch(
        (0.3, y_center - height/2 - 1.0), 8.0, 0.3,
        boxstyle="round,pad=0.03", facecolor=PALETTE["gray"], alpha=0.3,
        edgecolor=PALETTE["gray"], linewidth=1
    ))
    ax.text(4.3, y_center - height/2 - 0.85, "Documento original",
            ha="center", va="center", fontsize=9, color="#546E7A")

    save(fig, "fig_chunk_strategy.png", output_dir)


# ── Entry point ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Gera figuras de avaliação do MedBot")
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR))
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    set_style()
    print(f"Gerando figuras em: {output_dir}\n")

    plot_metrics_summary(output_dir)
    plot_ragas_radar(output_dir)
    plot_manual_eval(output_dir)
    plot_latency(output_dir)
    plot_chunk_strategy(output_dir)

    print(f"\n✅ 5 figuras geradas com sucesso!")


if __name__ == "__main__":
    main()
