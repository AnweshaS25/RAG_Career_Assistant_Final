import os
import tempfile

import streamlit as st

from src.rag_chain import build_rag_chain


# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="AI Career Assistant",
    page_icon="📄",
    layout="wide"
)

st.title("📄 AI Career Assistant")
st.markdown("Upload one or more PDFs and ask questions about them.")

# -----------------------------
# Session State Initialization
# -----------------------------
if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# -----------------------------
# Sidebar
# -----------------------------
with st.sidebar:
    st.header("📂 Upload Documents")

    uploaded_files = st.file_uploader(
        "Upload one or more PDF files",
        type=["pdf"],
        accept_multiple_files=True
    )

    process_button = st.button("Process Documents")