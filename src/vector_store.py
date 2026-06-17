from langchain_chroma import Chroma

from src.config import CHROMA_DB_DIR
from src.embeddings import get_embedding_model

embedding_model = get_embedding_model()


def build_vector_store(chunks):
    """
    Builds and stores embeddings in ChromaDB.
    """

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=CHROMA_DB_DIR
    )

    return vector_store