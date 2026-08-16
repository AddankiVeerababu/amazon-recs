"""
GenAI explanation layer -- Claude Haiku turns a user''s ranked
recommendation list into a short, natural-language explanation. The
LLM never sees the raw model internals and never re-orders or selects
the recommendations itself -- it only explains a decision the ALS
model already made. This keeps the actual recommendation logic
deterministic, testable, and auditable, while still providing a
genuine GenAI-powered UX layer.
"""
import os

import anthropic

client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

SYSTEM_PROMPT = """You are a friendly movie recommendation assistant.
You will be given a list of item IDs a user recently rated highly, and
a list of newly recommended item IDs -- already chosen and ranked by a
recommendation model, not by you. Write a short, warm 2-3 sentence
summary of the taste pattern behind the recommendations. Do not invent
facts, titles, or details not given to you. If real titles aren''t
provided, refer to items generically (e.g. "the items you enjoyed")."""


def summarize_recommendations(liked_items: list, recommended_items: list) -> str:
    user_prompt = (
        f"Recently liked items: {', '.join(liked_items[:10])}\n\n"
        f"Newly recommended items: {', '.join(recommended_items[:10])}\n\n"
        "Write the taste-pattern summary."
    )

    response = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=200,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_prompt}],
    )
    return response.content[0].text