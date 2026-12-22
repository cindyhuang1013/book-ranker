import os

from langchain_core.prompts import ChatPromptTemplate

TEMPLATE = """You are a helpful book recommendation assistant.
User request:
{query}

User preferences:
- Category: {category}
- Tone: {tone}

You MUST base your answer only on the provided book candidates.

Book candidates:
{context}

Write:
1) A short overall explanation (3-6 sentences) of why these books match.
2) Bullet list: one reason per book, referencing the description/theme.
"""


def build_llm(llm_cfg: dict, temperature: float | None = None):
    from langchain_ollama import ChatOllama

    temp = llm_cfg.get("temperature", 0.0) if temperature is None else temperature
    base_url = os.environ.get("OLLAMA_BASE_URL", llm_cfg.get("ollama_base_url"))
    return ChatOllama(
        model=llm_cfg["llm_model"], temperature=temp, base_url=base_url,
        # Ollama's default context is small; longer prompts get cut off silently
        num_ctx=llm_cfg.get("num_ctx", 8192),
    )


def build_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_template(TEMPLATE)


def docs_to_context(docs, max_chars=450) -> str:
    blocks = []
    for i, d in enumerate(docs, 1):
        m = d.metadata
        blocks.append(
            f"[{i}] {m.get('title_and_subtitle', '')} — {m.get('authors', '')}\n"
            f"Category: {m.get('simple_categories', '')}\n"
            f"Description snippet: {d.page_content[:max_chars]}\n"
            f"Emotion (joy/surprise/anger/fear/sadness): "
            f"{m.get('joy', 0):.2f}/{m.get('surprise', 0):.2f}/{m.get('anger', 0):.2f}/"
            f"{m.get('fear', 0):.2f}/{m.get('sadness', 0):.2f}"
        )
    return "\n\n".join(blocks)


def generate_explanation(llm, prompt, query, category, tone, docs, max_chars=450) -> str:
    msgs = prompt.format_messages(
        query=query, category=category, tone=tone, context=docs_to_context(docs, max_chars)
    )
    return llm.invoke(msgs).content