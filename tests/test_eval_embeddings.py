from app.retrieval.embeddings import HashingEmbedder
from ml_pipeline.evaluate_rag import _run_blocking

EMBED = HashingEmbedder(64)


def test_runs_without_an_event_loop():
    assert len(_run_blocking(EMBED.embed_query("refund policy"))) == 64


async def test_runs_inside_a_running_event_loop():
    # Ragas calls the sync embedding methods from inside its own loop; asyncio.run() fails there.
    vector = _run_blocking(EMBED.embed_query("refund policy"))
    assert vector == await EMBED.embed_query("refund policy")
    assert len(_run_blocking(EMBED.embed_documents(["a", "b"]))) == 2
