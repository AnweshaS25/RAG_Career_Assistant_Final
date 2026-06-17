import os

from dotenv import load_dotenv

# Load variables from .env
load_dotenv()

# API Keys
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY not found. Please add it to your .env file.")

# Embedding Model
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Chroma Database Directory
CHROMA_DB_DIR = "./chroma_db"

# Chunking Parameters
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Number of retrieved chunks
TOP_K = 4

# Default LLM
LLM_MODEL = "gemini-2.5-flash"

# Data Folder
DATA_FOLDER = "data"