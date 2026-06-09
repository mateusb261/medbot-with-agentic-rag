from langchain_ollama import ChatOllama
from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
import requests

from rag.tools import create_tools


class AgenticRAG:

    def __init__(
        self,
        retriever,
        model="llama3.2:3b",  # melhor estabilidade que gemma em muitos setups
        temperature=0.0,
        api_url="http://localhost:11434",
    ):

        self.api_url = api_url

        # 🔥 importante: evita streaming instável
        self.llm = ChatOllama(
            model=model,
            temperature=temperature,
            base_url=api_url,
            streaming=False,
            request_timeout=300  # 🔥 importante
        )

        self.tools, self.search_engine = create_tools(retriever)

        self.agent = self.llm.bind_tools(self.tools)

    def check_health(self) -> bool:
        """
        Verifica se o Ollama está acessível.
        """
        try:
            response = requests.get(
                f"{self.api_url}/api/tags",
                timeout=3
            )
            return response.status_code == 200
        except Exception:
            return False

    # 🔥 REMOVIDO async (isso aqui estabiliza 80% dos bugs)
    def query(self, question: str, max_iterations: int = 5, callback_fn: callable = None):

        self.search_engine.reset_sources()

        def report(msg):
            if callback_fn:
                callback_fn(msg)
            print(msg)

        system_prompt = """
        You are a research assistant for a medical clinic.

        Use 'semantic_search' whenever you need information from the knowledge base.
        
        Available documents include:
        - agendamento.txt: schedules, channels, and cancellations.
        - convenios.txt: accepted health plans and tables.
        - especialidades.txt: medical specialties and exams.
        - preparo_exames.txt: instructions for exams (fasting, etc.).
        - politicas_gerais.txt: LGPD, records, and general rules.

        You can perform multiple searches.
        If you need information from a specific file, use the 'filename' argument.

        Always use retrieved context to answer.
        If nothing is found, say explicitly that the information is not in the documents and suggest contacting the clinic.
        """

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=question),
        ]

        for iteration in range(max_iterations):

            # 🔥 SYNC invoke (evita RemoteProtocolError)
            response = self.agent.invoke(messages)

            messages.append(response)

            if response.content:
                report(f"Pensamento: {response.content}")

            # 🔴 FINAL ANSWER
            if not response.tool_calls:

                return {
                    "answer": response.content,
                    "sources": self.search_engine.get_sources(),
                }

            # 🔧 TOOL EXECUTION LOOP
            for tool_call in response.tool_calls:

                tool_name = tool_call["name"]
                tool_args = tool_call["args"]

                report(f"Usando ferramenta '{tool_name}' com argumentos: {tool_args}")

                result = None

                for tool in self.tools:
                    if tool.name == tool_name:
                        # 🧹 LIMPEZA DE ARGUMENTOS (heurística para lidar com alucinações de formato do LLM)
                        if isinstance(tool_args, dict):
                            # Caso o LLM passe {'query': {'type': 'string', 'value': 'texto'}} ou similar
                            for key in ["query", "filename"]:
                                if key in tool_args and isinstance(tool_args[key], dict):
                                    # Tenta extrair o valor real se estiver aninhado
                                    nested = tool_args[key]
                                    if "value" in nested:
                                        tool_args[key] = nested["value"]
                                    elif "type" in nested and len(nested) == 1:
                                        # Se for apenas {'type': 'string'}, é um erro de geração, 
                                        # tentamos usar a própria pergunta como fallback
                                        if key == "query":
                                            tool_args[key] = question
                                    elif len(nested) > 0:
                                        # Pega o primeiro valor string que encontrar
                                        for k, v in nested.items():
                                            if isinstance(v, str):
                                                tool_args[key] = v
                                                break

                        result = tool.invoke(tool_args)
                        break

                if result is None:
                    result = f"Unknown tool: {tool_name}"

                messages.append(
                    ToolMessage(
                        content=result,
                        tool_call_id=tool_call["id"],
                    )
                )

        return {
            "answer": "Maximum iterations reached.",
            "sources": self.search_engine.get_sources(),
        }