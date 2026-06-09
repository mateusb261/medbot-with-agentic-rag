# rag/tools.py

from langchain_core.tools import tool


class SemanticSearchTool:

    def __init__(self, retriever):
        self.retriever = retriever
        self.all_chunks = []

    def reset_sources(self):
        """
        Limpa as fontes acumuladas da pergunta anterior.
        """
        self.all_chunks = []

    def search(self, query: str, filename: str = None) -> str:

        chunks = self.retriever.retrieve(query, filter_filename=filename)

        # Acumula os resultados para posterior exibição
        self.all_chunks.extend(chunks)

        if not chunks:
            return "Nenhum resultado encontrado."

        formatted = []

        for i, chunk in enumerate(chunks, 1):
            formatted.append(
                f"[Resultado {i}]\n"
                f"Fonte: {chunk['metadata'].get('filename', 'desconhecida')}\n"
                f"{chunk['text']}"
            )

        return "\n\n---\n\n".join(formatted)

    def get_sources(self):

        unique = {}

        for chunk in self.all_chunks:
            key = (
                chunk["metadata"].get("filename"),
                chunk["text"]
            )

            if key not in unique:
                unique[key] = chunk

        return list(unique.values())


def create_tools(retriever):

    search_engine = SemanticSearchTool(retriever)

    @tool
    def semantic_search(query: str, filename: str = None) -> str:
        """
        Busca informações na base vetorial.
        Use quando precisar consultar documentos.
        Pode filtrar por um arquivo específico usando o argumento 'filename'.
        """
        return search_engine.search(query, filename=filename)

    return [semantic_search], search_engine