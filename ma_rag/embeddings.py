import os
import re
from typing import List, Sequence

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

_CLIENT: OpenAI | None = None


def get_client() -> OpenAI:
    global _CLIENT
    if _CLIENT is not None:
        return _CLIENT

    openai_key = os.environ.get("OPENAI_API_KEY")
    litellm_key = os.environ.get("LITELLM_API_KEY")
    litellm_base_url = os.environ.get("LITELLM_BASE_URL")

    if openai_key:
        _CLIENT = OpenAI(api_key=openai_key)
        return _CLIENT

    if litellm_key and litellm_base_url:
        _CLIENT = OpenAI(api_key=litellm_key, base_url=litellm_base_url)
        return _CLIENT

    raise RuntimeError("No API key found. Set OPENAI_API_KEY or LITELLM_API_KEY/LITELLM_BASE_URL in the environment.")


def embed_texts(
    texts: Sequence[str],
    model: str | None = None,
) -> List[List[float]]:
    if not texts:
        return []

    client = get_client()
    mdl = model or os.environ.get("EMBEDDING_MODEL")
    if not mdl:
        raise RuntimeError("EMBEDDING_MODEL must be set for RAG embeddings.")

    response = client.embeddings.create(
        model=mdl,
        input=list(texts),
    )
    return [item.embedding for item in response.data]


def embed_text(text: str, model: str | None = None) -> List[float]:
    return embed_texts([text], model=model)[0]