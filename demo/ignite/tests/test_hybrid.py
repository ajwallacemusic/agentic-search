"""The no-model hybrid baseline: one hybrid search per source, nothing else."""

from agentic_search.core.types import Document, TextPart
from agentic_search.embedders.local import HashEmbedder
from demo.ignite.hybrid import HybridDriver, hybrid_harness_for

DOCS = {"docs": [Document(doc_id=i, content=[TextPart(text=t)]) for i, t in [
    ("d1", "Aspirin relieves headache and mild pain."),
    ("d2", "Fever is a raised body temperature."),
    ("d3", "Castles were built in medieval Europe.")]]}


async def test_one_hybrid_search_per_source_then_stops():
    h = hybrid_harness_for(DOCS, {"docs": "medical notes"}, HashEmbedder())
    async with h:
        await h.setup()
        res = await h.search("aspirin for a headache", mode="retrieval")
    assert res.keys()[0] == "docs:d1"
    assert res.usage.tool_calls == 1 and res.usage.cost_usd == 0
    calls = [e for e in res.trace.events if e.type == "tool_call"]
    assert [c.data["name"] for c in calls] == ["hybrid_search"]
    assert not res.trace.of_type("judge")


async def test_driver_plans_nothing_after_turn_zero():
    class View:
        turn = 1
    assert (await HybridDriver(["docs"]).plan(View(), [])).calls == []


def test_hybrid_is_an_eval_mode_that_runs_as_retrieval():
    from demo.ignite.eval import RUN_MODE

    assert RUN_MODE["hybrid"] == "retrieval"
