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

    if process_button:
        if not uploaded_files:
            st.warning("Please upload at least one PDF.")
        else:
            with st.spinner("Processing documents.."):
                pdf_paths=[]

                for upload_file in uploaded_files:
                    temp_file=tempfile.NamedTemporaryFile( delete=False,
                                                          suffix=".pdf")
                    temp_file.write(upload_file.read())

                    temp_file.close()

                    pdf_paths.append(temp_file.name)

                rag_chain = build_rag_chain(pdf_paths)

                st.session_state.rag_chain=rag_chain

            st.success("Documents processed successfuly")

for message in st.session_state.chat_history:

    with st.chat_message(
        message["role"]
    ):
        st.markdown(
            message["content"]
        )

question = st.chat_input(
    "Ask a question about your documents..."
    )

if question:
        if st.session_state.rag_chain is None:
            st.warning("please process documents first")
        else:
            st.session_state.chat_history.append(
                {
                    "role":"user",
                    "content":question
                }
            )
            with st.chat_message("user"):
                st.markdown(question)
            with st.spinner("Thinking..."):

                response=(
                    st.session_state.rag_chain.invoke(
                        {
                            "input":question
                        }
                    )
                )

                answer=response["answer"]

            with st.chat_message("assistant"):
                st.markdown(answer)

            st.session_state.chat_history.append(
                {
                    "role":"assistant",
                    "content": answer
                }
            )