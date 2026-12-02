# Final Practical Reflection — PUSL3205

## 1. Evolution of Understanding Across the Module
Completing these six laboratory sessions provided a complete, hands-on progression through modern NLP and Generative AI:
* **From Bag-of-Words to Transformers (Labs 01 & 03):** Starting with traditional sentiment analysis (76.5% accuracy using Bag-of-Words and Logistic Regression) highlighted the limitations of context-blind models. Implementing a decoder-only Tiny Transformer from scratch in PyTorch demonstrated how causal masked self-attention and positional embeddings enable next-token prediction, and how scaling layers and epochs directly lowers validation perplexity (from 2.82 to 2.66).
* **Prompting, Fine-Tuning, and RAG Trade-offs (Labs 02, 04 & 05):** Collaborating with an LLM to design *UniFlow AI* showed the power of zero-shot ideation. Fine-tuning `Qwen2.5-0.5B-Instruct` with 4-bit QLoRA taught me how to adapt a model's persona within a 14.56 GB T4 GPU, while also exposing a critical limitation: small fine-tuning datasets (30 Q&A pairs) can still cause factual hallucinations on exact numbers. Building the local RAG pipeline with Ollama and ChromaDB directly solved this by grounding answers strictly in retrieved PDF chunks.
* **Autonomous AI Agents (Lab 06):** Extending the local LLM with tool calling, persistent SQLite memory, and RAG retrieval transformed a passive text generator into an active assistant capable of executing OS tasks and recalling user context.

## 2. Key Technical Challenges & Solutions
* **GPU Precision Compatibility (Lab 04):** Encountered a `BFloat16` grad-scaling error on the Tesla T4 GPU during QLoRA training, which was resolved by disabling `fp16`/`bf16` mixed precision in `SFTConfig`.
* **Windows Path Length Limits (Lab 05):** Installing Python packages inside a deeply nested OneDrive directory triggered a Windows 260-character path error. Relocating the virtual environment to a short local path (`C:\rag_lab`) resolved the issue and kept the repository clean.

## 3. Practical Skills Gained
* End-to-end Python implementation using PyTorch, Hugging Face (`transformers`, `peft`, `trl`, `bitsandbytes`), LangChain, ChromaDB, Ollama, SQLite, and Streamlit.
* Critical decision-making on when to use prompting, QLoRA fine-tuning, RAG, or agentic tool use based on accuracy, privacy, and hardware constraints.
* Maintaining a structured, reproducible technical portfolio using GitHub and Markdown documentation.
