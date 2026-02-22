import os
from dotenv import load_dotenv

load_dotenv()

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

MODEL_NAME = "models/gemini-2.5-flash"

def main():
    print("Loading embeddings...")
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    print("Loading vector store...")
    vectorstore = FAISS.load_local(
        "index",
        embeddings,
        allow_dangerous_deserialization=True
    )

    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        temperature=0.3
    )



    # Prompt template
    template = """
    You are a helpful assistant.
    Use the provided context to answer the question.
    If the answer is not in the context, say you don't know.

    Context:
    {context}

    Question:
    {question}
    """

    prompt = ChatPromptTemplate.from_template(template)

    # New RAG chain (modern way)
    rag_chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    print("Gemini RAG Ready! Type 'exit' to quit.\n")

    while True:
        query = input("Ask a question: ")

        if query.lower() == "exit":
            break

        response = rag_chain.invoke(query)
        print("\nAnswer:", response)
        print("\n" + "-"*50 + "\n")

if __name__ == "__main__":
    main()