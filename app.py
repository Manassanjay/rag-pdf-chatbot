import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_huggingface import HuggingFacePipeline
from langchain_huggingface import ChatHuggingFace
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser



load_dotenv()

embedding_function = HuggingFaceEmbeddings(model="sentence-transformers/all-MiniLM-L6-v2")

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
    search_kwargs = {"k":6}
)

result=retriever.invoke("How many buses did Blue Bird sell in 2024")
#print(result[0].page_content)

pipe = HuggingFacePipeline.from_model_id(
       model_id="Qwen/Qwen2.5-1.5B-Instruct",
       task="text-generation",
       pipeline_kwargs={"max_new_tokens": 256, "return_full_text": False},
   )


llm = ChatHuggingFace(llm=pipe)

#print(llm.invoke("What is a school bus?").content)

def fromat_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


message = """

You are a report analyst. You will be give a report and question to annswer based on Blue Birds 2024 annual report.

use ONLY the give context below

If you dont know the answer, say "I dont know the answer to that question"

Blue Birds 2024 annual report:
{context}

Question : {question}

Answer: 


"""

prompt_template = ChatPromptTemplate.from_template((message))

rag_chain = ({"context": retriever,  "question" : RunnablePassthrough()}
              |prompt_template
              |llm
              |StrOutputParser()
)

# response= rag_chain.invoke("give me the total number of buses sold by Blue Bird in 2024")
# print(response)

while True:
    question=input("Please enter your question regarding Blue Bird 2024 annual report:  ")
    if question.lower() in {"exit", "quit"}:
        break
    answer = rag_chain.invoke(question)
    print(answer)
    
    source_docs = retriever.invoke(question)
    answer = rag_chain.invoke(question)
    print(answer)

    pages = sorted({
        doc.metadata["page"] + 1
        for doc in source_docs
        if doc.metadata.get("page") is not None
    })
    print("Sources: pages", pages)









