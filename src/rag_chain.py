from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import (
    create_stuff_documents_chain,
)

from src.loader import load_pdfs
from src.splitter import split_documents
from src.vector_store import build_vector_store
from src.retriever import get_retriever
from src.llm import get_llm
from src.prompts import RAG_PROMPT


def build_rag_chain(pdf_paths):
    """
    Builds the complete RAG pipeline.

    Parameters:
        pdf_paths (list): List of PDF file paths.

    Returns:
        RetrievalChain: A LangChain Retrieval Chain.
    """

    # Step 1: Load PDFs
    documents = load_pdfs(pdf_paths)

    # Step 2: Split documents into chunks
    chunks = split_documents(documents)

    # Step 3: Create Chroma Vector Store
    vector_store = build_vector_store(chunks)

    # Step 4: Create Retriever
    retriever = get_retriever(vector_store)

    # Step 5: Load LLM
    llm = get_llm()

    # Step 6: Create Document Chain
    document_chain = create_stuff_documents_chain(
        llm=llm,
        prompt=RAG_PROMPT,
    )

    # Step 7: Create Retrieval Chain
    rag_chain = create_retrieval_chain(
        retriever=retriever,
        combine_docs_chain=document_chain,
    )

    return rag_chain