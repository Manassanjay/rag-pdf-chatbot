from langchain_huggingface import HuggingFaceEndpoint
from langchain_huggingface import HuggingFacePipeline
from langchain_huggingface import ChatHuggingFace
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

from ingest import get_retriever


retriever = get_retriever()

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