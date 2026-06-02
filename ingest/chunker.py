"""
ingest/chunker.py
-----------------
Estratégia de chunking para documentos clínicos.

JUSTIFICATIVA DA ESTRATÉGIA:
  - Tamanho do chunk: 512 tokens (~400 palavras em PT-BR)
    Motivo: chunks maiores preservam contexto médico completo
    (ex: instruções de preparo de exame não devem ser cortadas ao meio).
    Modelos de embedding como MiniLM aceitam até 512 tokens.

  - Sobreposição (overlap): 64 tokens (~50 palavras)
    Motivo: garante que informações na borda entre chunks não sejam perdidas.
    Em FAQs clínicas, respostas podem continuar após um ponto de corte.

  - Preservação de parágrafos: sim
    Motivo: documentos clínicos usam parágrafos como unidade semântica natural.
    Cortar no meio de um parágrafo prejudica coerência e recuperação.

  - Separadores em ordem de prioridade: \n\n (parágrafo) → \n (linha) → ". " (frase)
    Garante que o contexto clínico permaneça coeso.
"""

import re
import logging
from typing import List, Dict, Any

logger = logging.getLogger(__name__)

# Configuração padrão
DEFAULT_CHUNK_SIZE    = 512   # em caracteres (aproximação de tokens para PT-BR)
DEFAULT_CHUNK_OVERLAP = 64    # sobreposição entre chunks consecutivos
SEPARATORS = ["\n\n", "\n", ". ", "? ", "! ", " "]


def _estimate_tokens(text: str) -> int:
    """Estimativa simples: ~4 chars por token para português."""
    return len(text) // 4


def split_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[str]:
    """
    Divide texto em chunks usando separadores hierárquicos.

    Algoritmo (Recursive Character Splitting):
    1. Tenta dividir pelo separador de maior hierarquia (\n\n)
    2. Se algum segmento ainda for maior que chunk_size, subdivide
       usando o próximo separador na hierarquia
    3. Reagrupa segmentos pequenos até atingir chunk_size
    4. Aplica overlap copiando o final do chunk anterior para o início do próximo
    """

    def _split_by_separator(text: str, separators: List[str]) -> List[str]:
        if not separators:
            return [text]
        sep = separators[0]
        remaining_seps = separators[1:]
        parts = text.split(sep)
        result = []
        for part in parts:
            part = part.strip()
            if not part:
                continue
            if len(part) > chunk_size and remaining_seps:
                result.extend(_split_by_separator(part, remaining_seps))
            else:
                result.append(part)
        return result

    # 1. Divisão inicial
    segments = _split_by_separator(text, SEPARATORS)

    # 2. Reagrupamento com controle de tamanho
    chunks = []
    current_chunk = ""

    for segment in segments:
        # Se adicionar o segmento não excede o limite, acumula
        if len(current_chunk) + len(segment) + 1 <= chunk_size:
            current_chunk = (current_chunk + "\n" + segment).strip()
        else:
            # Salva chunk atual se não estiver vazio
            if current_chunk:
                chunks.append(current_chunk)
            # Inicia novo chunk (com overlap do anterior)
            if chunks and chunk_overlap > 0:
                overlap_text = chunks[-1][-chunk_overlap:]
                current_chunk = (overlap_text + "\n" + segment).strip()
            else:
                current_chunk = segment

    # Adiciona o último chunk
    if current_chunk:
        chunks.append(current_chunk)

    # Remove duplicatas mantendo ordem
    seen = set()
    unique_chunks = []
    for c in chunks:
        c_clean = c.strip()
        if c_clean and c_clean not in seen:
            seen.add(c_clean)
            unique_chunks.append(c_clean)

    return unique_chunks


def chunk_document(
    doc: Dict[str, Any],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[Dict[str, Any]]:
    """
    Divide um documento em chunks e adiciona metadados para rastreabilidade.

    Cada chunk retorna:
        {
            "chunk_id": identificador único do chunk,
            "source": arquivo de origem,
            "filename": nome do arquivo,
            "chunk_index": posição do chunk no documento,
            "total_chunks": total de chunks do documento,
            "text": conteúdo do chunk,
            "char_count": tamanho em caracteres,
            "estimated_tokens": estimativa de tokens
        }
    """
    chunks = split_text(doc["content"], chunk_size, chunk_overlap)
    total = len(chunks)

    result = []
    for i, chunk_text in enumerate(chunks):
        chunk_id = f"{doc['filename']}_chunk_{i:04d}"
        result.append({
            "chunk_id": chunk_id,
            "source": doc["source"],
            "filename": doc["filename"],
            "chunk_index": i,
            "total_chunks": total,
            "text": chunk_text,
            "char_count": len(chunk_text),
            "estimated_tokens": _estimate_tokens(chunk_text),
        })

    logger.info(
        f"{doc['filename']}: {total} chunks "
        f"(avg {sum(c['char_count'] for c in result)//max(total,1)} chars/chunk)"
    )
    return result


def chunk_documents(
    docs: List[Dict[str, Any]],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[Dict[str, Any]]:
    """Processa lista de documentos e retorna todos os chunks."""
    all_chunks = []
    for doc in docs:
        all_chunks.extend(chunk_document(doc, chunk_size, chunk_overlap))
    logger.info(f"Total de chunks gerados: {len(all_chunks)}")
    return all_chunks
