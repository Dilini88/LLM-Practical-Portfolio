import os
import tempfile
import streamlit as st
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate

st.set_page_config(page_title="University AI Assistant", page_icon="🎓")
st.title("🎓 University AI Assistant")
st.caption("Ask questions based on uploaded university PDF documents")

# Sidebar: PDF Upload
with st.sidebar:
    st.header("📄 Upload University PDFs")
    uploaded_files = st.file_uploader("Upload one or more PDF files", type=["pdf"], accept_multiple_files=True)
    process_btn = st.button("Process PDFs")

embeddings = OllamaEmbeddings(model="qwen3-embedding:0.6b")
llm = ChatOllama(model="llama3.2:3b", temperature=0.2)

if "vectorstore" not in st.session_state:
    if os.path.exists("./chroma_db"):
        st.session_state.vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
    else:
        st.session_state.vectorstore = None

if process_btn and uploaded_files:
    with st.spinner("Processing uploaded PDFs..."):
        all_docs = []
        for uploaded_file in uploaded_files:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.getvalue())
                loader = PyMuPDFLoader(tmp.name)
                all_docs.extend(loader.load())
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = splitter.split_documents(all_docs)
        st.session_state.vectorstore = Chroma.from_documents(chunks, embeddings)
        st.success(f"Processed {len(uploaded_files)} PDF(s) into {len(chunks)} chunks!")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if user_query := st.chat_input("Ask your university question..."):
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    if st.session_state.vectorstore is None:
        answer = "Please upload and process at least one PDF document first."
    else:
        retriever = st.session_state.vectorstore.as_retriever(search_kwargs={"k": 4})
        docs = retriever.invoke(user_query)
        context = "\n\n".join([d.page_content for d in docs])
        prompt = ChatPromptTemplate.from_template(
            "Answer based ONLY on the provided university document context:\n\n{context}\n\nQuestion: {question}\nAnswer:"
        )
        response = (prompt | llm).invoke({"context": context, "question": user_query})
        answer = response.content

    st.session_state.messages.append({"role": "assistant", "content": answer})
    with st.chat_message("assistant"):
        st.markdown(answer)