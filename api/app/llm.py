import asyncio
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Protocol
from xml.sax.saxutils import escape

import tiktoken
from openai import AsyncOpenAI

from app.config import Settings
from app.schemas import ChunkHit

MODEL_RATES_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-6-luna": (0.10, 0.50),
    "gpt-6.1-terra": (1.00, 5.00),
    "gpt-6.1-sol": (2.00, 10.00),
    "gpt-6.2-sol": (2.00, 10.00),
    "gpt-6.2-astra": (8.00, 40.00),
    "gpt-4o-mini": (0.15, 0.60),
}

MODELS_DISALLOWING_NONE_REASONING: tuple[str, ...] = (
    "gpt-6-astra",
    "gpt-6.1-sol",
    "gpt-6.2-sol",
    "gpt-6.2-astra",
)

COMPLEX_QUERY_RE = re.compile(
    r"\b(?:compare|comparison|difference|differ|versus|vs\.?|ratio|total|sum|"
    r"calculate|percentage|percent|growth|change\s+between|trade-?offs?|"
    r"reconcile|both|across|contrast)\b",
    re.IGNORECASE,
)

CITATION_TAG_RE = re.compile(r"\[([a-z0-9-]+):p\.(\d+)\]")

SYSTEM_PROMPT = """You are a precise technical document intelligence assistant.
Answer the user's question strictly and exclusively using the <source> blocks provided.

Mandatory Evidence-Audit Protocol:
1. Before writing your response, verify whether every sub-part of the user's question is explicitly supported by the provided <source> blocks.
2. Cite every factual claim inline using the exact slug format [doc_id:p.X] matching the source's id and page attributes (for example, [bosch-bme680:p.7]). Never invent or guess a doc_id or page number.
3. Never extrapolate, estimate, or introduce numbers, SKUs, dates, or policies not present in the <source> blocks.
4. If the <source> blocks do not contain enough evidence to answer the question (or a specific sub-part such as future projections not in the filing), explicitly state what is missing and refuse to speculate.
5. Keep answers concise, structured, and directly grounded in the quoted documentation."""


@dataclass(slots=True)
class LLMUsage:
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float
    model_id: str
    reasoning_effort: str | None = None


@dataclass(slots=True)
class CitationAudit:
    cited_tags: list[str]
    valid_tags: list[str]
    unverified_tags: list[str]
    all_valid: bool


def estimate_cost_usd(model_id: str, input_tokens: int, output_tokens: int) -> float:
    in_rate, out_rate = MODEL_RATES_PER_1M.get(model_id, (0.10, 0.50))
    cost = (input_tokens * in_rate + output_tokens * out_rate) / 1_000_000.0
    return round(cost, 6)


def resolve_reasoning_effort(
    *, query: str, model_id: str, configured_effort: str
) -> str | None:
    """Resolve reasoning_effort for GPT-6+ models with auto low->medium escalation."""
    if not model_id.startswith("gpt-6"):
        return None

    if configured_effort == "auto":
        is_complex = (
            bool(COMPLEX_QUERY_RE.search(query))
            or query.count("?") >= 2
            or len(query.split()) >= 28
        )
        effort = "medium" if is_complex else "low"
    else:
        effort = configured_effort

    if effort == "none" and any(
        model_id.startswith(prefix) for prefix in MODELS_DISALLOWING_NONE_REASONING
    ):
        return "low"

    return effort


def order_chunks_for_prompt(chunks: list[ChunkHit]) -> list[ChunkHit]:
    """Sort top-K chunks by (doc_id, page_number) so multi-page tables read sequentially."""
    return sorted(chunks, key=lambda c: (c.doc_id, c.page_number))


def format_xml_context(chunks: list[ChunkHit]) -> str:
    ordered = order_chunks_for_prompt(chunks)
    blocks: list[str] = []
    for ch in ordered:
        section = escape(ch.section_header or "General", {'"': "&quot;"})
        doc_attr = escape(ch.doc_id, {'"': "&quot;"})
        body = escape(ch.text)
        blocks.append(
            f'<source id="{doc_attr}" page="{ch.page_number}" section="{section}">\n'
            f"{body}\n"
            f"</source>"
        )
    return "\n\n".join(blocks)


def verify_citations(answer_text: str, chunks: list[ChunkHit]) -> CitationAudit:
    """Deterministically verify every [doc_id:p.X] tag against retrieved chunks."""
    allowed_pairs = {(c.doc_id, c.page_number) for c in chunks}
    seen: set[str] = set()
    cited: list[str] = []
    valid: list[str] = []
    unverified: list[str] = []

    for doc_id, page_str in CITATION_TAG_RE.findall(answer_text):
        tag = f"[{doc_id}:p.{page_str}]"
        if tag in seen:
            continue
        seen.add(tag)
        cited.append(tag)
        if (doc_id, int(page_str)) in allowed_pairs:
            valid.append(tag)
        else:
            unverified.append(tag)

    return CitationAudit(
        cited_tags=cited,
        valid_tags=valid,
        unverified_tags=unverified,
        all_valid=len(unverified) == 0,
    )


class LLMProvider(Protocol):
    @property
    def model_id(self) -> str: ...

    def stream_answer(
        self,
        *,
        query: str,
        chunks: list[ChunkHit],
        usage_out: LLMUsage,
    ) -> AsyncIterator[str]: ...


class MockLLMProvider:
    """Zero-cost offline LLM provider producing valid [doc_id:p.X] grounded citations."""

    @property
    def model_id(self) -> str:
        return "mock-grounded-v1"

    async def stream_answer(
        self,
        *,
        query: str,
        chunks: list[ChunkHit],
        usage_out: LLMUsage,
    ) -> AsyncIterator[str]:
        usage_out.model_id = self.model_id
        usage_out.reasoning_effort = None
        usage_out.input_tokens = 0
        usage_out.output_tokens = 0
        usage_out.estimated_cost_usd = 0.0

        ordered = order_chunks_for_prompt(chunks[:3])
        lines: list[str] = ["Based on the retrieved technical documentation:\n\n"]
        for ch in ordered:
            cite = f"[{ch.doc_id}:p.{ch.page_number}]"
            clean_text = " ".join(ch.text.split())
            excerpt = clean_text[:240].rstrip(" ,;:")
            lines.append(f"- {excerpt}... {cite}\n")

        full_text = "".join(lines)
        step = 28
        for i in range(0, len(full_text), step):
            await asyncio.sleep(0.01)
            yield full_text[i : i + step]


class OpenAILLMProvider:
    """Live OpenAI streaming provider with adaptive GPT-6 reasoning and parameter guards."""

    def __init__(self, settings: Settings):
        if not settings.has_openai_key:
            raise ValueError(
                "LLM_PROVIDER=openai requires a valid OPENAI_API_KEY in .env."
            )
        self._model = settings.llm_model
        self._configured_effort = settings.llm_reasoning_effort
        self._client = AsyncOpenAI(api_key=settings.openai_api_key.strip())

    @property
    def model_id(self) -> str:
        return self._model

    async def stream_answer(
        self,
        *,
        query: str,
        chunks: list[ChunkHit],
        usage_out: LLMUsage,
    ) -> AsyncIterator[str]:
        effort = resolve_reasoning_effort(
            query=query,
            model_id=self._model,
            configured_effort=self._configured_effort,
        )
        usage_out.model_id = self._model
        usage_out.reasoning_effort = effort

        context_xml = format_xml_context(chunks)
        user_prompt = (
            f"<question>\n{escape(query)}\n</question>\n\n"
            f"<retrieved_sources>\n{context_xml}\n</retrieved_sources>"
        )

        request_kwargs: dict[str, Any] = {
            "model": self._model,
            "stream": True,
            "stream_options": {"include_usage": True},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        }
        if effort is not None:
            request_kwargs["reasoning_effort"] = effort
            if effort == "none":
                request_kwargs["temperature"] = 0.1
        else:
            request_kwargs["temperature"] = 0.1

        stream = await self._client.chat.completions.create(**request_kwargs)

        collected: list[str] = []
        prompt_tokens = 0
        completion_tokens = 0

        async for event in stream:
            if event.usage is not None:
                prompt_tokens = int(event.usage.prompt_tokens or 0)
                completion_tokens = int(event.usage.completion_tokens or 0)
            if event.choices:
                delta = event.choices[0].delta.content
                if delta:
                    collected.append(delta)
                    yield delta

        if prompt_tokens == 0 and completion_tokens == 0:
            enc = tiktoken.get_encoding("cl100k_base")
            prompt_tokens = len(enc.encode(SYSTEM_PROMPT + user_prompt))
            completion_tokens = len(enc.encode("".join(collected)))

        usage_out.input_tokens = prompt_tokens
        usage_out.output_tokens = completion_tokens
        usage_out.estimated_cost_usd = estimate_cost_usd(
            self._model, prompt_tokens, completion_tokens
        )


def build_llm_provider(settings: Settings) -> LLMProvider:
    if settings.llm_provider == "openai":
        return OpenAILLMProvider(settings)
    return MockLLMProvider()
