"""The no-model baseline: one hybrid search (BM25 + embedding, fused by rank) of the question
text per source. No planner, no judge, no second turn. This is the "plain search" lane that the
agent loop is compared against, in the eval and on stage.
"""

from __future__ import annotations

from typing import Any

from agentic_search import Budget, Harness
from agentic_search.backends.files import FilesBackend
from agentic_search.core.types import Document
from agentic_search.embedders.base import Embedder
from agentic_search.models.base import PlannerView, PlanResult, ToolCall, ToolSpec

HYBRID_LIMIT = 20


class HybridDriver:
    """Turn 0: one `hybrid_search` of the question text per source. Later turns: nothing."""

    id = "hybrid-all-sources"
    supports_images = False

    def __init__(self, sources: list[str], limit: int = HYBRID_LIMIT):
        self.sources = sources
        self.limit = limit

    async def plan(self, view: PlannerView, tools: list[ToolSpec]) -> PlanResult:
        if view.turn > 0:
            return PlanResult(calls=[])
        text = view.question.as_text()
        return PlanResult(calls=[ToolCall(id=f"hybrid-{s}", name="hybrid_search",
                                          arguments={"source": s, "text": text,
                                                     "field": "embedding", "limit": self.limit})
                                 for s in self.sources])

    async def run_delegate(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError


def hybrid_harness_for(docs: dict[str, list[Document]], descriptions: dict[str, str],
                       embedder: Embedder, budget: dict[str, Any] | None = None) -> Harness:
    """A retrieval-mode harness over `docs` whose only move is one hybrid search per source.
    It has no analyzer, so nothing judges the results and no model is called."""
    backends = [FilesBackend.from_documents(s, d, embedder=embedder, collection=s,
                                            description=descriptions[s])
                for s, d in docs.items()]
    return Harness(backends, HybridDriver(list(docs)), embedders=[embedder], mode="retrieval",
                   budget=Budget(**budget) if budget else None)
