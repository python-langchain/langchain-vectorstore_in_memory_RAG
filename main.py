import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.chains.retrieval import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain import hub


if __name__ == "__main__":
    print("hi")
    pdf_path = "/Users/roshanjoshi/Desktop/langchain-projects/vectorstore_in_memory/2210.03629v3.pdf"
    loader = PyPDFLoader(file_path=pdf_path)

    documents = loader.load()
    text_splitter = CharacterTextSplitter(
        chunk_size=1000, chunk_overlap=30, separator="\n"
    )

    docs = text_splitter.split_documents(documents=documents)

    googleApiKey = os.environ["GOOGLE_API_KEY"]

    embeddings = OllamaEmbeddings(
        model="llama3",
    )
    vectorstore = FAISS.from_documents(docs, embedding=embeddings)
    vectorstore.save_local("faiss_index_react_paper")  # index name

    new_vectorstore = FAISS.load_local(
        "faiss_index_react_paper",
        embeddings=embeddings,
        allow_dangerous_deserialization=True,
    )
    llm = ChatOllama(model="llama3")

    retrieval_qa_chat_prompt = hub.pull("langchain-ai/retrieval-qa-chat")
    combine_docs_chain = create_stuff_documents_chain(llm, retrieval_qa_chat_prompt)
    retrieval_chain = create_retrieval_chain(
        new_vectorstore.as_retriever(), combine_docs_chain
    )

    res = retrieval_chain.invoke({"input": "Give the gist of ReAct in 3 sentences"})
    print(res["answer"])
