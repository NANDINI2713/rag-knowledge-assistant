import os
from langchain_openai import AzureChatOpenAI
from langchain.chains import RetrievalQAWithSourcesChain
from app.core.indexer import get_vector_store

def get_qa_chain():
    llm = AzureChatOpenAI(
        azure_deployment=os.getenv("AZURE_CHAT_DEPLOYMENT"),
        azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
        api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        api_version="2024-02-01",
        temperature=0
    )
    store = get_vector_store()
    retriever = store.as_retriever(search_kwargs={"k": 5})
    return RetrievalQAWithSourcesChain.from_chain_type(
        llm=llm, retriever=retriever, return_source_documents=True
    )

def query_knowledge_base(question: str) -> dict:
    chain = get_qa_chain()
    result = chain.invoke({"question": question})
    sources = list({doc.metadata.get("source", "") for doc in result["source_documents"]})
    return {"answer": result["answer"], "sources": sources}