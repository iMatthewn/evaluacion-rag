"""Juez de fidelidad: comprueba cada afirmación contra el contexto.

No sustituye a una revisión humana, pero convierte "creo que alucina" en una tasa
reproducible. El juez recibe únicamente la pregunta, el contexto y la respuesta; nunca
el conocimiento del modelo como fuente de verdad.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass

from asistente_rag.providers.base import ChatMessage, LLMProvider

JUDGE_SYSTEM = (
    "Eres un evaluador estricto de fidelidad documental. Recibes una PREGUNTA, un "
    "CONTEXTO y una RESPUESTA. Divide la respuesta en afirmaciones atómicas y decide "
    "si cada una está respaldada directamente por el CONTEXTO.\n"
    "Devuelve SOLO JSON válido con esta forma exacta:\n"
    '{"afirmaciones": [{"texto": "afirmación", "soportada": true}]}\n'
    "Reglas:\n"
    "1. Una afirmación solo es soportada si el contexto la implica directamente.\n"
    "2. Si la respuesta se niega a responder, devuelve una lista vacía.\n"
    "3. No añadas explicaciones, markdown ni claves adicionales."
)

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class Claim:
    text: str
    supported: bool


@dataclass(frozen=True, slots=True)
class JudgeVerdict:
    claims: list[Claim]
    error: str | None = None
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total(self) -> int:
        return len(self.claims)

    @property
    def supported(self) -> int:
        return sum(1 for claim in self.claims if claim.supported)

    @property
    def unsupported(self) -> int:
        return self.total - self.supported

    @property
    def hallucination_rate(self) -> float:
        """Proporción de afirmaciones sin respaldo. Sin afirmaciones devuelve 0.0."""

        return self.unsupported / self.total if self.total else 0.0

    @property
    def support_rate(self) -> float:
        return self.supported / self.total if self.total else 0.0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


def build_judge_prompt(question: str, context: str, answer: str) -> str:
    return (
        f"PREGUNTA:\n{question}\n\n"
        f"CONTEXTO:\n{context}\n\n"
        f"RESPUESTA:\n{answer}\n\n"
        "Devuelve el JSON con las afirmaciones."
    )


def _strip_fences(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = _FENCE.sub("", stripped)
    return stripped.strip()


def parse_judge_response(text: str) -> list[Claim]:
    """Convierte la salida del juez en afirmaciones tipadas.

    Acepta bloques ```json y texto alrededor del objeto para tolerar modelos que
    añaden una frase antes del JSON.
    """

    payload_text = _strip_fences(text)
    start = payload_text.find("{")
    if start == -1:
        raise ValueError("la respuesta del juez no contiene un objeto JSON")
    end = payload_text.rfind("}")
    candidate = payload_text[start : end + 1] if end > start else payload_text[start:]

    try:
        payload = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise ValueError(f"JSON inválido del juez: {exc}") from exc

    if not isinstance(payload, dict):
        raise ValueError("la respuesta del juez debe ser un objeto JSON")
    raw_claims = payload.get("afirmaciones")
    if not isinstance(raw_claims, list):
        raise ValueError("falta la lista 'afirmaciones'")

    claims: list[Claim] = []
    for raw in raw_claims:
        if not isinstance(raw, dict):
            raise ValueError("cada afirmación debe ser un objeto")
        claim_text = raw.get("texto")
        supported = raw.get("soportada")
        if not isinstance(claim_text, str) or not isinstance(supported, bool):
            raise ValueError("cada afirmación necesita 'texto' y 'soportada'")
        claims.append(Claim(text=claim_text, supported=supported))
    return claims


async def judge_answer(
    chat: LLMProvider,
    question: str,
    context: str,
    answer: str,
) -> JudgeVerdict:
    """Llama al juez y devuelve el veredicto, incluso si el JSON es inválido."""

    started = time.perf_counter()
    completion = await chat.complete(
        [
            ChatMessage.system(JUDGE_SYSTEM),
            ChatMessage.user(build_judge_prompt(question, context, answer)),
        ],
        temperature=0.0,
        max_tokens=512,
    )
    latency_ms = (time.perf_counter() - started) * 1000

    try:
        claims = parse_judge_response(completion.text)
        error = None
    except ValueError as exc:
        claims = []
        error = str(exc)

    return JudgeVerdict(
        claims=claims,
        error=error,
        latency_ms=latency_ms,
        prompt_tokens=completion.prompt_tokens,
        completion_tokens=completion.completion_tokens,
    )
