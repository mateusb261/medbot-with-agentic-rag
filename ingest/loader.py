"""
ingest/loader.py
----------------
Carrega documentos de múltiplos formatos (PDF, TXT, HTML) e retorna
uma lista padronizada de dicionários com metadados.

Formatos suportados:
  - .txt / .md  → leitura direta com encoding UTF-8
  - .pdf        → extração via pdfplumber (preserva layout de tabelas)
  - .html / .htm → parsing com BeautifulSoup (remove tags, mantém texto)
"""

import os
import logging
from pathlib import Path
from typing import List, Dict, Any
import re
import fitz  # PyMuPDF

logger = logging.getLogger(__name__)


def load_txt(file_path: str) -> str:
    """Lê arquivo de texto puro (TXT ou MD)."""
    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()

def clean_pdf_text(text: str) -> str:
    # Remove hífen com quebra de linha
    text = re.sub(r"-\n", "", text)

    # Junta linhas quebradas no meio de frase
    text = re.sub(r"\n(?=[a-zà-ú])", " ", text)

    # Mantém separação de parágrafos
    text = re.sub(r"\n{2,}", "\n\n", text)

    # Corrige palavras coladas (heurística)
    text = re.sub(r"([a-zà-ú])([A-Z])", r"\1 \2", text)

    # Espaço entre letras e números
    text = re.sub(r"([a-zà-ú])(\d)", r"\1 \2", text)
    text = re.sub(r"(\d)([a-zà-ú])", r"\1 \2", text)

    # Remove múltiplos espaços
    text = re.sub(r"[ \t]+", " ", text)

    return text.strip()

def load_pdf(file_path: str) -> str:
    """
    Extrai texto de PDF usando PyMuPDF (fitz).
    Melhor para textos corridos e PDFs acadêmicos.
    """
    try:
        import fitz  # PyMuPDF

        text_parts = []
        doc = fitz.open(file_path)

        for page in doc:
            page_text = page.get_text("text")

            # Ignora páginas vazias ou lixo
            if page_text and len(page_text.strip()) > 20:
                text_parts.append(page_text)

        full_text = "\n\n".join(text_parts)
        return clean_pdf_text(full_text)

    except ImportError:
        logger.warning("PyMuPDF não encontrado, tentando PyPDF2...")
        import PyPDF2

        text_parts = []
        with open(file_path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages:
                text_parts.append(page.extract_text() or "")

        full_text = "\n\n".join(text_parts)
        return clean_pdf_text(full_text)

def load_html(file_path: str) -> str:
    """
    Extrai texto de HTML usando BeautifulSoup.
    Remove scripts, estilos e tags de navegação.
    """
    from bs4 import BeautifulSoup
    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
        html_content = f.read()
    soup = BeautifulSoup(html_content, "html.parser")
    # Remove elementos não-textuais
    for tag in soup(["script", "style", "nav", "footer", "head"]):
        tag.decompose()
    return soup.get_text(separator="\n", strip=True)


# Mapeamento de extensão → função de carga
LOADERS = {
    ".txt": load_txt,
    ".md":  load_txt,
    ".pdf": load_pdf,
    ".html": load_html,
    ".htm":  load_html,
}


def load_document(file_path: str) -> Dict[str, Any]:
    """
    Carrega um único documento e retorna dicionário padronizado.

    Retorna:
        {
            "source": caminho do arquivo,
            "filename": nome do arquivo,
            "extension": extensão,
            "content": texto extraído,
            "char_count": total de caracteres
        }
    """
    path = Path(file_path)
    ext = path.suffix.lower()

    if ext not in LOADERS:
        raise ValueError(f"Formato não suportado: {ext}. "
                         f"Formatos aceitos: {list(LOADERS.keys())}")

    logger.info(f"Carregando documento: {path.name}")
    content = LOADERS[ext](file_path)

    return {
        "source": str(path.absolute()),
        "filename": path.name,
        "extension": ext,
        "content": content,
        "char_count": len(content),
    }


def load_directory(directory: str) -> List[Dict[str, Any]]:
    """
    Carrega recursivamente todos os documentos suportados em um diretório.

    Ignora arquivos ocultos e diretórios __pycache__.
    Retorna lista ordenada pelo nome do arquivo.
    """
    dir_path = Path(directory)
    if not dir_path.is_dir():
        raise NotADirectoryError(f"Diretório não encontrado: {directory}")

    docs = []
    for file_path in sorted(dir_path.rglob("*")):
        if file_path.is_file() and file_path.suffix.lower() in LOADERS:
            if not any(part.startswith(".") for part in file_path.parts):
                try:
                    doc = load_document(str(file_path))
                    docs.append(doc)
                    logger.info(f"  ✓ {file_path.name} ({doc['char_count']} chars)")
                except Exception as e:
                    logger.error(f"  ✗ Erro ao carregar {file_path.name}: {e}")

    logger.info(f"Total de documentos carregados: {len(docs)}")
    return docs
