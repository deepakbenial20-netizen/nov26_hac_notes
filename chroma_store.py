'''
chroma db : store vectors locally
it creates a vector store in the current directory
sqlite db : stores vectors in a sqlite db

'''

import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv
load_dotenv(override=True)

PDF_PATH = "/Volumes/Work/Nov26_HAC_Langchain/gpt-1paper.pdf"
DB_DIR = "./first_chroma_db"
COLLECTION = "gpt-1-paper"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# create a loader object 
loader = PyPDFLoader(PDF_PATH)
print("Loader object created successfully ......")

# create the document object
document_objects = loader.load()

# print the first document object
print("Document object created successfully ......")
print(f"Length of document objects being created : {len(document_objects)}")  # print the length of the document object
print(f"First document object : {document_objects[0].page_content}")  

print("="* 50)
print("Chunking process started ......")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size = CHUNK_SIZE,
    chunk_overlap = CHUNK_OVERLAP
)

# apply the text splitter to the document object
chunks = text_splitter.split_documents(document_objects)
print(f"Chunks created successfully ...... Total chunks : {len(chunks)}")
print("="* 50)
print(f"First chunk : {chunks[0].page_content}")  # print the first chunk
print("="* 50)
print(f"Second chunk : {chunks[1].page_content}")  # print the second

print("="* 50)

# generate id for chunks
ids = [f"chunk_{i}" for i in range(len(chunks))]

# defining the embedding model
embedding = OpenAIEmbeddings(
    model = "text-embedding-3-small",
    openai_api_key = os.getenv("OPENAI_API_KEY")
)

# create the vector store

vector_store = Chroma(
    collection_name = COLLECTION,
    embedding_function = embedding,
    persist_directory = DB_DIR
)

# send each chunk to the vector store
vector_store.add_documents(chunks, ids = ids)
print("Chunks stored in Chroma : ", len(vector_store.get()["ids"]) )

# read the sample chunks from the vector store
# want 3 chunks to be read from the vector store
stored = vector_store.get(limit=3,
                            include = ["metadatas", "documents", "embeddings"])

for i in range(len(stored["ids"])):
    vector = stored["embeddings"][i]
    print(f"Chunk {i}: ")
    print(f"ID: {stored['ids'][i]}")
    print(f"Textual chunk: {stored['documents'][i]}")
    print(f"Metadata: {stored['metadatas'][i]}")
    print("Embedding vector length: ", len(vector))
    print(f"First 10 vectors per chunk: {vector[:10]}")
    print("="* 50)
    