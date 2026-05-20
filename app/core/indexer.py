import os
from langchain_openai import AzureOpenAIEmbeddings
from langchain_community.vectorstores.pgvector import PGVector
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import DirectoryLoader, TextFileLoader

CHUNK_SIZE = 512
CHUNK_OVERLAP = 64
CONNECTION_STRING = os.getenv("POSTGRES_CONNECTION_STRING")
COLLECTION_NAME = "knowledge_base"

def get_embeddings():
    return AzureOpenAIEmbeddings(
        azure_deployment=os.getenv("AZURE_EMBEDDING_DEPLOYMENT"),
        azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
        api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        api_version="2024-02-01"
    )

def get_vector_store():
    return PGVector(
        connection_string=CONNECTION_STRING,
        embedding_function=get_embeddings(),
        collection_name=COLLECTION_NAME
    )

def index_documents(directory: str = "data/raw"):
    loader = DirectoryLoader(directory, glob="**/*.txt")
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    chunks = splitter.split_documents(docs)
    store = get_vector_store()
    store.add_documents(chunks)
    print(f"Indexed {len(chunks)} chunks from {len(docs)} documents.")
    return len(chunks)