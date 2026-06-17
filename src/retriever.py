from src.config import TOP_K


def get_retriever(vector_store):
    """
    Returns a retriever for semantic search.
    """

    retriever = vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": TOP_K,
            "fetch_k": 10
        }
    )

    return retriever