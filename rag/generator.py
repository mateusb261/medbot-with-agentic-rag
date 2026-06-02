"""
rag/generator.py
----------------
Geração de resposta com LLM open-source via Ollama.

JUSTIFICATIVA DO MODELO (llama3.2:3b):
  Modelo: Meta Llama 3.2 3B (self-hosted via Ollama)

  Razões da escolha para FAQ clínico em PT-BR:
  1. CAPACIDADE EM PORTUGUÊS: Llama 3.2 foi treinado com dados multilíngues
     significativos, incluindo PT-BR. Performa bem em QA e seguimento de instruções.
  2. TAMANHO: 3B params → roda em CPU comum (8GB RAM), sem GPU necessária.
     Ideal para deploy local em clínicas com hardware limitado.
  3. LICENÇA: Meta Llama 3.2 License — uso comercial permitido para <700M MAU.
  4. LATÊNCIA: ~2-5s por resposta em CPU moderna — aceitável para FAQ.
  5. OLLAMA: serve o modelo via API compatível com OpenAI, facilitando
     integração e troca futura de modelo sem alterar código.

  Alternativa de fallback: mistral:7b (melhor qualidade, ~7GB RAM, mais lento)
  Pode ser configurada via variável MODEL_NAME no .env.

TEMPLATE DE PROMPT:
  Segue a estrutura padrão de RAG com instruções explícitas para:
  - Responder apenas com base no contexto fornecido
  - Admitir quando a informação não está disponível
  - Não inventar dados (alucinação é crítico em contexto médico)
  - Responder em Português Brasileiro
"""

import logging
import os
from typing import List, Dict, Any, Optional, Generator

logger = logging.getLogger(__name__)

DEFAULT_MODEL   = os.getenv("OLLAMA_MODEL", "phi3:mini")
DEFAULT_API_URL = os.getenv("OLLAMA_API_URL", "http://localhost:11434")

# ---- Prompt Template ----
SYSTEM_PROMPT = """Você é o MedBot, assistente virtual da Clínica Saúde Integral.
Seu papel é responder perguntas de pacientes sobre agendamentos, exames, convênios e serviços da clínica.

REGRAS IMPORTANTES:
1. Responda APENAS com base nas informações do contexto fornecido abaixo.
2. Se a informação não estiver no contexto, diga: "Não encontrei essa informação na nossa base. Para mais detalhes, entre em contato pelo (92) 3200-0000."
3. Nunca invente dados, telefones, horários ou nomes de médicos.
4. Seja claro, objetivo e amigável. Use linguagem simples, acessível a qualquer paciente.
5. Responda sempre em Português Brasileiro.
6. Se a pergunta envolver urgência médica, oriente imediatamente a ligar 192 (SAMU).
"""

RAG_TEMPLATE = """CONTEXTO DA BASE DE CONHECIMENTO:
{context}

PERGUNTA DO PACIENTE:
{question}

RESPOSTA DO MEDBOT:"""


def format_context(chunks: List[Dict[str, Any]]) -> str:
    """
    Formata os chunks recuperados em um bloco de contexto legível para o LLM.
    Inclui identificação da fonte para transparência.
    """
    parts = []
    for i, chunk in enumerate(chunks, 1):
        source = chunk["metadata"].get("filename", "documento")
        score  = chunk.get("rerank_score", chunk.get("score", 0))
        parts.append(
            f"[Fonte {i}: {source} | relevância: {score:.2f}]\n{chunk['text']}"
        )
    return "\n\n---\n\n".join(parts)


def build_prompt(question: str, chunks: List[Dict[str, Any]]) -> str:
    """Monta o prompt completo com contexto e pergunta."""
    context = format_context(chunks)
    return RAG_TEMPLATE.format(context=context, question=question)


class OllamaGenerator:
    """
    Interface com o servidor Ollama para geração de respostas.
    Suporta streaming e resposta completa.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        api_url: str = DEFAULT_API_URL,
        temperature: float = 0.1,   # baixa temperatura → respostas mais factuais
        max_tokens: int = 512,
    ):
        self.model       = model
        self.api_url     = api_url
        self.temperature = temperature
        self.max_tokens  = max_tokens

    def _call_ollama(
        self,
        prompt: str,
        stream: bool = False,
    ) -> Dict[str, Any]:
        """Chama a API do Ollama (/api/generate)."""
        import requests
        import json

        payload = {
            "model":  self.model,
            "prompt": prompt,
            "system": SYSTEM_PROMPT,
            "stream": stream,
            "options": {
                "temperature":   self.temperature,
                "num_predict":   self.max_tokens,
                "stop": ["PERGUNTA DO PACIENTE:", "CONTEXTO DA BASE"],
            },
        }

        response = requests.post(
            f"{self.api_url}/api/generate",
            json=payload,
            stream=stream,
            timeout=1000,
        )
        response.raise_for_status()
        return response

    def generate(
        self,
        question: str,
        chunks: List[Dict[str, Any]],
    ) -> str:
        """
        Gera resposta completa (sem streaming).

        Args:
            question: pergunta do usuário
            chunks: contexto recuperado pelo Retriever

        Returns:
            Texto da resposta gerada pelo LLM
        """
        if not chunks:
            return (
                "Não encontrei informações relacionadas à sua pergunta na nossa base. "
                "Para mais detalhes, entre em contato pelo (92) 3200-0000 "
                "ou acesse www.saudeintegral.com.br."
            )

        prompt = build_prompt(question, chunks)
        logger.info(f"Gerando resposta com {self.model} para: '{question[:60]}...'")

        try:
            response = self._call_ollama(prompt, stream=False)
            import json
            data = response.json()
            answer = data.get("response", "").strip()
            logger.info(f"Resposta gerada ({len(answer)} chars).")
            return answer
        except Exception as e:
            logger.error(f"Erro ao chamar Ollama: {e}")
            return (
                "Ocorreu um erro ao processar sua pergunta. "
                "Por favor, tente novamente ou entre em contato com a recepção."
            )

    def generate_stream(
        self,
        question: str,
        chunks: List[Dict[str, Any]],
    ) -> Generator[str, None, None]:
        """
        Gera resposta em streaming (token por token).
        Útil para interface responsiva no Streamlit/FastAPI SSE.
        """
        if not chunks:
            yield (
                "Não encontrei informações relacionadas à sua pergunta na nossa base. "
                "Para mais detalhes, entre em contato pelo (92) 3200-0000."
            )
            return

        prompt = build_prompt(question, chunks)
        try:
            import json
            response = self._call_ollama(prompt, stream=True)
            for line in response.iter_lines():
                if line:
                    data = json.loads(line)
                    token = data.get("response", "")
                    if token:
                        yield token
                    if data.get("done", False):
                        break
        except Exception as e:
            logger.error(f"Erro no streaming Ollama: {e}")
            yield "\n[Erro ao gerar resposta. Por favor, tente novamente.]"

    def check_health(self) -> bool:
        """Verifica se o servidor Ollama está acessível."""
        try:
            import requests
            r = requests.get(f"{self.api_url}/api/tags", timeout=5)
            return r.status_code == 200
        except Exception:
            return False

    def list_models(self) -> List[str]:
        """Lista os modelos disponíveis no servidor Ollama."""
        try:
            import requests
            r = requests.get(f"{self.api_url}/api/tags", timeout=5)
            data = r.json()
            return [m["name"] for m in data.get("models", [])]
        except Exception:
            return []
