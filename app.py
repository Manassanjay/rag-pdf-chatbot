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

pipe = HuggingFacePipeline.from_model_id(
       model_id="Qwen/Qwen2.5-1.5B-Instruct",
       task="text-generation",
       pipeline_kwargs={"max_new_tokens": 256, "return_full_text": False, "do_sample": False,},
   )


llm = ChatHuggingFace(llm=pipe)

#print(llm.invoke("What is a school bus?").content)

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)




message = """

You are a strict report analyst. You will be give a report and question to annswer based on Blue Birds 2024 annual report.

use ONLY the give context below.

Answer using only the context. 

CRITICAL: Do NOT add, subtract, multiply, divide, or output equations/LaTeX. Copy exact numbers only.

Do not make any assumptions.
Do not attach numbers or facts from adjacent tables or other companies to an entity not explicitly named with them in the context.

If the context doesn't state the answer, reply exactly: "I don't know."

Answer in atmost 2 sentences.

Example:
Q: How many red apples are left?
Context: 50 total apples in stock. 12 red apples sold.
A: The context states 12 red apples were sold, not how many are left.

Example 2:
Q: What were Thomas Built Buses' net sales in 2024?
Context: Blue Bird recorded net sales of $1,242,885 thousand in fiscal 2024 across its bus portfolio.
A: I don't know.



Blue Birds 2024 annual report:
{context}

Question : {question}

Answer: 


"""

prompt_template = ChatPromptTemplate.from_template((message))

rag_chain = ({"context": retriever | format_docs,  "question" : RunnablePassthrough()}
              |prompt_template
              |llm
              |StrOutputParser()
)

# response= rag_chain.invoke("give me the total number of buses sold by Blue Bird in 2024")
# print(response)

if __name__ == "__main__":
    while True:
        question = input("Please enter your question regarding Blue Bird 2024 annual report:  ").strip()
        if question.lower() in {"exit", "quit"}:
            break

        source_docs = retriever.invoke(question)
        answer = rag_chain.invoke(question)
        print(answer)

        if "i don't know" not in answer.lower():
            pages = sorted({
                doc.metadata["page"] + 1
                for doc in source_docs
                if doc.metadata.get("page") is not None
            })
            print("Sources: pages", pages)









