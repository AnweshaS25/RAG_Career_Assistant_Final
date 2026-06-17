from langchain_community.document_loaders import PyPDFLoader
# from src.config import DATA_FOLDER


def load_pdfs(pdf_paths):
    """
    Loads one or more PDF files and returns
    a list of LangChain Document objects.
    """

    documents = []

    for pdf_path in pdf_paths:
        loader = PyPDFLoader(pdf_path)
        docs = loader.load()

        documents.extend(docs)

    return documents