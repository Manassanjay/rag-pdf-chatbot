# 1. Import the PDF loader

# 2. Import the text splitter

# 3. Create the loader with your PDF's filename

# 4. Load the PDF into a variable called data

# 5. Create the splitter (chunk_size=1000, chunk_overlap=100)

# 6. Split the loaded documents into a variable called docs

# 7. Print how many pages you loaded
# 8. Print how many chunks you made
# 9. Print the text of the first chunk

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_huggingface import HuggingFacePipeline
from langchain_huggingface import ChatHuggingFace

load_dotenv()




Loader = PyPDFLoader("annreport.pdf")

data  = Loader.load()

chunk_size = 1000
chunk_overlap = 100

rc_splitter = RecursiveCharacterTextSplitter(
    separators=["\n\n", "\n", " ", ""],
    chunk_size=chunk_size, 
    chunk_overlap=chunk_overlap
)

docs=rc_splitter.split_documents(data)

# print(len(data), "pages loaded")
# print(len(docs), "chunks created")
# print(docs[0].page_content)


embedding_function = HuggingFaceEmbeddings(model="sentence-transformers/all-MiniLM-L6-v2")

vectorstore = Chroma.from_documents(
    docs,
    embedding = embedding_function,
    persist_directory="chroma_db"


)


retriever = vectorstore.as_retriever(
    search_type = "similarity",
    search_kwargs = {"k":4}
)

result=retriever.invoke("How many buses did Blue Bird sell in 2024")
#print(result[0].page_content)

pipe = HuggingFacePipeline.from_model_id(
       model_id="Qwen/Qwen2.5-1.5B-Instruct",
       task="text-generation",
       pipeline_kwargs={"max_new_tokens": 256},
   )


llm = ChatHuggingFace(llm=pipe)

print(llm.invoke("What is a school bus?").content)


