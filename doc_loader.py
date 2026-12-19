'''
doc loader : 
creates document objects

'''
from langchain_community.document_loaders import PyPDFLoader # pip install pypdf
PATH = "/Volumes/Work/Nov26_HAC_Langchain/gpt-1paper.pdf"

# create the loader object
loader = PyPDFLoader(PATH)
print("Loader object created ")

# create the document object : page content and metadata
document_object = loader.load()
print("Document object created ")
print(f"Textual dump : \n{document_object}")
print("How many document objects : ", len(document_object))
# 12 will be created - in pdfs : 1 page = 1 document object
print("="*50)
print("Page content of Document object 1 : ", document_object[0].page_content)
print("Metadata of Document object 1 : ", document_object[0].metadata)