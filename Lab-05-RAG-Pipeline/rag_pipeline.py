from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate

DB_DIR = "./chroma_db"

embeddings = OllamaEmbeddings(model="qwen3-embedding:0.6b")
vectorstore = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

llm = ChatOllama(model="llama3.2:3b", temperature=0.2)

prompt = ChatPromptTemplate.from_template("""
Answer the user's question based ONLY on the provided university document context.
If the answer is not in the context, say "I cannot find this information in the provided documents."

Context:
{context}

Question: {question}
Answer:
""")

while True:
    query = input("\nAsk a university question (or exit): ")
    if query.lower() == "exit":
        break
    docs = retriever.invoke(query)
    context = "\n\n".join([d.page_content for d in docs])
    chain = prompt | llm
    response = chain.invoke({"context": context, "question": query})
    print(f"\nAnswer: {response.content}")