# Lab 05: Retrieval-Augmented Generation (RAG) Pipeline

## 1. Laboratory Session
* **Lab Number:** Lab 05
* **Title:** Building a Local RAG Pipeline & University AI Assistant

## 2. Objective
To design and implement an end-to-end local Retrieval-Augmented Generation (RAG) pipeline using LangChain, ChromaDB, Ollama (`llama3.2:3b` and `qwen3-embedding:0.6b`), and Streamlit, enabling users to upload university PDF documents and ask grounded questions.

## 3. Tasks and Implementation
* **Environment Setup:** Created an isolated Python 3.12 virtual environment (`rag_env`) in `C:\rag_lab` and installed LangChain, ChromaDB, PyMuPDF, and Streamlit. Saved dependencies in [`requirements.txt`](requirements.txt).
* **Local Models via Ollama:** Pulled `llama3.2:3b` for text generation and `qwen3-embedding:0.6b` for generating dense vector embeddings locally.
* **Document Ingestion ([`ingest.py`](ingest.py)):** Loaded university PDF documents using `PyMuPDFLoader`, split text into 1,000-character chunks (with 200-character overlap) via `RecursiveCharacterTextSplitter`, and stored embeddings in a persistent `ChromaDB` vector store.
* **CLI RAG Pipeline ([`rag_pipeline.py`](rag_pipeline.py)):** Built a command-line Q&A loop that retrieves the top-4 relevant chunks (`k=4`) from ChromaDB and passes them as context to `llama3.2:3b` with a strict grounding prompt.
* **Streamlit Chat Interface ([`app.py`](app.py)):** Built an interactive web chat window supporting dynamic multi-PDF uploads, real-time chunking/indexing, and conversational Q&A.

## 4. Results and Evidence

### CLI RAG Pipeline Output
Tested the terminal pipeline with questions on RAG and Indexing, producing concise, document-grounded answers.
![CLI RAG Output](screenshots/cli_rag_output.PNG)

### Streamlit University AI Assistant Output
Tested the web interface with a query (*"Explain vector database"*) where the exact definition was not explicitly stated in the uploaded PDF.
![Streamlit Chat Output](screenshots/streamlit_chat.PNG)

## 5. Observations
* **Grounded Responses & Reduced Hallucinations:** When asked *"What is Retrieval Augmented Generation?"* and *"explain indexing"*, the CLI pipeline retrieved exact definitions from the indexed PDFs. When asked *"Explain vector database"* in the Streamlit app, the model transparently noted that the document did not provide a direct explanation and only inferred from the LangChain context—demonstrating effective hallucination control.
* **Environment Challenges:** Initial package installation inside a deeply nested OneDrive directory failed due to the Windows 260-character path limit (`OSError`). Moving the project to a short local path (`C:\rag_lab`) resolved the issue cleanly.
* **Local Execution Trade-offs:** Running `llama3.2:3b` and `qwen3-embedding:0.6b` locally via Ollama ensured complete data privacy with zero API costs, though inference speed depended on local hardware resources.

## 6. Learning Outcomes
* Understood the complete RAG workflow: document loading, chunking, embedding generation, vector storage (ChromaDB), similarity retrieval, and grounded LLM generation.
* Gained hands-on experience integrating LangChain with local Ollama models and building an interactive Streamlit UI with dynamic PDF upload support.
* Learned how RAG mitigates hallucinations compared to standalone LLMs or small-dataset fine-tuning.
