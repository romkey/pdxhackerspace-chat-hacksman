"""Reranking: score retrieved chunks against the question with a cross-encoder.

Vector search finds chunks whose embeddings are near the question's; a
reranker reads the question and each chunk together and scores how well
the chunk answers it, which is slower but much more precise. Two request
formats are supported, chosen by RERANK_API:

- "jina": POST {url}/rerank with {"model", "query", "documents", "top_n"},
  answered with {"results": [{"index", "relevance_score"}, ...]}. Jina's
  API (https://jina.ai/reranker/), Cohere's v1/v2 rerank API
  (https://docs.cohere.com/v2/reference/rerank), vLLM, llama.cpp's
  llama-server and Infinity all speak it.
- "tei": POST {url}/rerank with {"query", "texts", "truncate"}, answered with
  [{"index", "score"}, ...]: Hugging Face text-embeddings-inference
  (https://huggingface.github.io/text-embeddings-inference/), also accepted
  by llama-server.
"""

import logging
import math
from dataclasses import dataclass
from typing import Literal

import httpx

logger = logging.getLogger(__name__)

RerankApi = Literal["jina", "tei"]
RERANK_APIS: tuple[RerankApi, ...] = ("jina", "tei")


# Subword tokenizers split English into about 1.3 tokens per word, and URLs,
# code and numbers into far more; these keep the estimate on the high side,
# because a pair longer than the model's context is rejected outright.
TOKENS_PER_WORD = 1.5
CHARS_PER_TOKEN = 3
# The markers the model puts around a query/document pair, and some room.
PAIR_OVERHEAD_TOKENS = 8
# How much of the reranker's error answer goes in the log.
ERROR_BODY_CHARS = 500


def estimate_tokens(text: str) -> int:
    """A generous guess at how many tokens a reranker's tokenizer makes of `text`."""
    return max(
        math.ceil(len(text.split()) * TOKENS_PER_WORD), math.ceil(len(text) / CHARS_PER_TOKEN)
    )


def truncate_tokens(text: str, limit: int) -> str:
    """`text` cut so estimate_tokens says it fits in `limit` tokens."""
    limit = max(1, limit)
    words = text.split()
    max_words = max(1, int(limit / TOKENS_PER_WORD))
    if len(words) > max_words:
        text = " ".join(words[:max_words])
    max_chars = limit * CHARS_PER_TOKEN
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    # End on a whole word when there is one to end on.
    space = cut.rfind(" ")
    return cut[:space] if space > 0 else cut


def _parse_scores(data: object, api: RerankApi, count: int) -> list[float] | None:
    """One score per document, in the order they were sent; None if the
    response doesn't score every document."""
    if api == "jina":
        results = data.get("results") if isinstance(data, dict) else None
        score_key = "relevance_score"
    else:
        results = data
        score_key = "score"
    if not isinstance(results, list):
        return None
    scores: dict[int, float] = {}
    for item in results:
        if not isinstance(item, dict):
            return None
        index, score = item.get("index"), item.get(score_key)
        if (
            not isinstance(index, int)
            or isinstance(index, bool)
            or not 0 <= index < count
            or not isinstance(score, int | float)
            or isinstance(score, bool)
        ):
            return None
        scores[index] = float(score)
    if len(scores) != count:
        return None
    return [scores[index] for index in range(count)]


@dataclass(slots=True)
class Reranker:
    url: str
    model: str
    api: RerankApi = "jina"
    api_key: str | None = None
    timeout_seconds: float = 30.0
    context_length: int = 8192

    def _payload(self, query: str, documents: list[str]) -> dict[str, object]:
        if self.api == "tei":
            # TEI has no model field (it serves one model); truncate makes it
            # cut over-long pairs instead of rejecting the request.
            return {"query": query, "texts": documents, "truncate": True}
        return {
            "model": self.model,
            "query": query,
            "documents": documents,
            "top_n": len(documents),
        }

    def _log_refusal(self, url: str, response: httpx.Response) -> None:
        """Say why the reranker refused, in its own words when it gave any."""
        body = " ".join(response.text.split())[:ERROR_BODY_CHARS] or "(empty)"
        hint = ""
        if response.status_code in {400, 413, 422}:
            hint = (
                f"; if the model's context is shorter than RERANK_CONTEXT_LENGTH="
                f"{self.context_length}, lower it, and check RERANK_API={self.api}"
            )
        logger.warning(
            "Rerank request refused url=%s model=%s status=%d body=%s%s",
            url,
            self.model,
            response.status_code,
            body,
            hint,
        )

    async def rerank(self, query: str, documents: list[str]) -> list[float] | None:
        """A relevance score for each document, in order; higher is more
        relevant. None if the reranker fails, so callers can fall back to
        vector order."""
        if not documents:
            return []
        # Each query/document pair must fit the model's context; the query
        # gets at most a quarter of it.
        budget = max(2, self.context_length - PAIR_OVERHEAD_TOKENS)
        query_text = truncate_tokens(query.strip(), budget // 4)
        document_limit = max(1, budget - estimate_tokens(query_text))
        texts = [truncate_tokens(document, document_limit) for document in documents]
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        url = f"{self.url.rstrip('/')}/rerank"
        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                response = await client.post(
                    url, json=self._payload(query_text, texts), headers=headers
                )
                if response.is_error:
                    self._log_refusal(url, response)
                    return None
                data = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning(
                "Rerank request failed url=%s model=%s error_type=%s error=%s",
                url,
                self.model,
                type(exc).__name__,
                exc,
            )
            return None
        scores = _parse_scores(data, self.api, len(texts))
        if scores is None:
            logger.warning(
                "Rerank response from %s didn't score all %d documents; check RERANK_API=%s",
                url,
                len(texts),
                self.api,
            )
            return None
        logger.info("Reranked %d chunks with model=%s", len(texts), self.model)
        return scores
