import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv


load_dotenv()


def get_retriever():
    #embedding_function = HuggingFaceEmbeddings(model="sentence-transformers/all-MiniLM-L6-v2")
    embedding_function = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")

    if not os.path.exists("chroma_db"):
        print("First run, doing the work")
        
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
        
        vectorstore = Chroma.from_documents(
            docs,
            embedding = embedding_function,
            persist_directory="chroma_db"
        
        )

    else:
        print("Chroma db exists, fetching saved data")
        vectorstore=Chroma(
            persist_directory = "chroma_db",
            embedding_function = embedding_function

        )


    retriever = vectorstore.as_retriever(
        search_type = "similarity",
        search_kwargs = {"k":10}
    )

    result=retriever.invoke("How many buses did Blue Bird sell in 2024")
    #print(result[0].page_content)

    return retriever