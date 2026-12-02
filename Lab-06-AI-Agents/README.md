# Lab 06: Building Tool-Using AI Agents with Ollama

## 1. Laboratory Session
* **Lab Number:** Lab 06 (AI Agents)
* **Title:** Building a Tool-Using, Memory-Enabled, and RAG-Powered AI Agent with Ollama

## 2. Objective
To design and implement local AI Agents using LangChain and Ollama (`llama3.2:3b`) capable of autonomous tool selection, desktop automation, short-term and long-term SQLite memory persistence, and Retrieval-Augmented Generation (RAG) integration.

## 3. Tasks and Implementation
* **Part A & Exercise — Multi-Tool AI Agent ([`agent.py`](agent.py)):** Bound 6 custom Python tools to `llama3.2:3b` via LangChain's `.bind_tools()`: Windows Calculator automation (`pyautogui`), Date & Time retrieval, Notepad automation, File Search, File Creation, and System Information (`psutil`).
* **Part B & C — Memory & RAG-Powered Agent ([`mem_rag_agent.py`](mem_rag_agent.py)):** Extended the agent with short-term conversation history, persistent long-term memory backed by **SQLite** (`student_memory.db`), and a **ChromaDB RAG Search Tool** connected to the university knowledge base built in Lab 05.

## 4. Results and Evidence

### Part A: Calculator Automation Agent
The agent recognized the math query (`Calculate 25*4`), invoked `open_calculator`, launched Windows Calculator, entered the expression, and returned `100`.
![Calculator Agent](screenshots/calculator_agent.PNG)

### Multi-Tool Execution (Date/Time, System Specs, File Creation)
The agent accurately selected `get_current_datetime`, `get_system_info` (Windows 10, 11.7 GB RAM), and `create_text_file` (`C:\rag_lab\test.txt` with `"Hello World"`).
![Multi-Tool Execution](screenshots/multi_tools.PNG)

### Part B & C: SQLite Memory + RAG-Powered Agent
The agent saved the user's name to SQLite (`save_student_memory`), recalled it in a follow-up turn (`search_student_memory`), and retrieved university RAG documentation (`search_university_knowledge`) to explain Retrieval-Augmented Generation.
![Memory and RAG Agent](screenshots/mem_rag_agent.PNG)

## 5. Observations
* **Autonomous Tool Routing:** Even as a compact 3B local model, `llama3.2:3b` reliably selected the correct tool and structured JSON arguments for math, OS queries, file creation, memory operations, and RAG search.
* **Memory Persistence:** Combining short-term conversation history with an SQLite database allowed the agent to retain user facts cleanly without losing context.
* **RAG + Agent Synergy:** Integrating the Lab 05 ChromaDB retriever as a tool enabled the agent to decide *when* to consult external university documents versus when to use system tools or memory.

## 6. Learning Outcomes
* Learned how LLM tool calling (function calling) works using LangChain and Ollama.
* Gained practical experience implementing desktop automation, persistent SQLite long-term memory, and agentic RAG workflows.
