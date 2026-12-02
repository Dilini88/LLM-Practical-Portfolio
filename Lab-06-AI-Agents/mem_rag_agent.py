import sqlite3
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

# 1. SQLite Long-Term Memory සකස් කිරීම
conn = sqlite3.connect("student_memory.db", check_same_thread=False)
conn.execute("CREATE TABLE IF NOT EXISTS memories (id INTEGER PRIMARY KEY AUTOINCREMENT, content TEXT)")
conn.commit()

# 2. Lab 05 ChromaDB (RAG) Load කිරීම
embeddings = OllamaEmbeddings(model="qwen3-embedding:0.6b")
vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# 3. Tools නිර්මාණය කිරීම
@tool
def calculate_math(expression: str) -> str:
    """Performs mathematical calculations (e.g., '15 * 6')."""
    try:
        return str(eval(expression))
    except Exception as e:
        return f"Error: {e}"

@tool
def save_student_memory(fact: str) -> str:
    """Saves important information about the user (e.g., name, degree, interests) to long-term SQLite memory."""
    conn.execute("INSERT INTO memories (content) VALUES (?)", (fact,))
    conn.commit()
    return f"Saved to long-term memory: {fact}"

@tool
def search_student_memory(query: str) -> str:
    """Retrieves previously stored user information from long-term SQLite memory."""
    rows = conn.execute("SELECT content FROM memories").fetchall()
    if not rows:
        return "No matching memories found."
    return "Stored Memories:\n" + "\n".join([f"- {r[0]}" for r in rows])

@tool
def search_university_knowledge(query: str) -> str:
    """Searches the university PDF knowledge base (RAG) for academic information."""
    docs = retriever.invoke(query)
    if not docs:
        return "No relevant university documents found."
    return "\n\n".join([d.page_content for d in docs])

tools = [calculate_math, save_student_memory, search_student_memory, search_university_knowledge]
tool_map = {t.name: t for t in tools}

llm = ChatOllama(model="llama3.2:3b", temperature=0).bind_tools(tools)

# Short-term memory (Conversation history)
chat_history = [
    SystemMessage(content="You are an Intelligent Student AI Agent. Use save_student_memory when the user shares personal info (like their name), search_student_memory to recall user info, calculate_math for math, and search_university_knowledge for academic/PDF questions.")
]

print("=========================================")
print("INTELLIGENT STUDENT AI AGENT")
print("SHORT-TERM MEMORY | SQLITE MEMORY | RAG")
print("=========================================")

while True:
    query = input("\nYou: ")
    if query.lower() == "exit":
        break

    chat_history.append(HumanMessage(content=query))
    ai_msg = llm.invoke(chat_history)
    chat_history.append(ai_msg)

    if ai_msg.tool_calls:
        for tc in ai_msg.tool_calls:
            print(f"[TOOL SELECTED] {tc['name']}")
            print(f"[TOOL ARGUMENTS] {tc['args']}")
            result = tool_map[tc['name']].invoke(tc['args'])
            print(f"[TOOL RESULT] {str(result)[:250]}...")
            chat_history.append(ToolMessage(content=str(result), tool_call_id=tc['id']))
        final_response = llm.invoke(chat_history)
        chat_history.append(final_response)
        print(f"\nAgent: {final_response.content}")
    else:
        print(f"\nAgent: {ai_msg.content}")