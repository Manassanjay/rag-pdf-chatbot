from chain import rag_chain, retriever
from app import REFUSAL_PHRASES

eval_set = [
    
    ("What were Blue Bird's net sales and net income in fiscal 2024?",
        "Net sales were $1,347,154 thousand ($1,347.2M) and net income was $105,547 thousand."),

    ("How many buses did Blue Bird sell in fiscal 2024, and what was the order backlog at year-end?",
        "9,000 buses sold in fiscal 2024, with an order backlog of about 4,800 units (nearly 5,000) as of September 28, 2024."),

    ("Who supplies Blue Bird's electric powertrains and battery systems, and what is the joint venture for Type A buses?",
        "Accelera (a business segment of Cummins Inc.) supplies electric powertrains/batteries; Micro Bird Holdings, Inc. (50/50 JV with Girardin) produces Type A buses.",),
    
    ("How much did Blue Bird spend on research and development in fiscal 2024?",
        "$9.4 million (compared to $6.6 million in fiscal 2023 and $6.1 million in fiscal 2022)."),

    ("What was Blue Bird's Adjusted EBITDA and Adjusted EBITDA margin in fiscal 2024?",
        "$182,909 thousand ($182.9M), or 13.6'%' of net sales."),

    ("What is the capital of Peru? ", 
        "I dont know the answer to that question."),

    ("In what year was Blue Bird founded?", "1927."),                                      
    
    ("How many employees does Blue Bird have?", "2,560."),                                 
   
    ("How many low- and zero-emission buses are currently in operation?",
        "More than 25,000 propane, natural gas and electric buses."),                      
    
    ("Where are Blue Bird's manufacturing facilities?", 
        "Georgia and Quebec."),            
    
    ("How much cash and cash equivalents did Blue Bird have at September 28, 2024?",
        "$127.7 million."),                                                                
    
    ("How much additional borrowing was available under the revolving line of credit?",
        "$143.3 million."),                                                                
    
    ("What were net sales in fiscal 2023, and how much did they increase in fiscal 2024?",
        "$1,132.8 million in fiscal 2023; up $214.4 million, or 18.9%."),                  
    
    ("Could interest rate changes affect Blue Bird's profitability, and why?",
        "Yes. Its credit facility borrowings bear variable interest rates, and rate changes can't always be predicted, hedged, or offset."), 
    
    ("What was Blue Bird's net income in fiscal 2023?", 
        "$23,812 thousand."),              
    
    ("What was the Adjusted EBITDA margin in fiscal 2023?",
        "7.8%."),                      
    
    ("By what percentage did the number of buses sold increase in fiscal 2024?", 
        "6%."),   
   
    ("What is Blue Bird's stock price today?", 
        "I don't know."),
    
    ("What were IC Bus's net sales in 2024?", 
        "I don't know."),
    
    ("Who won the 2024 US presidential election?", 
        "I don't know."),
]

for question, expected_answer in eval_set:
    
    source_docs = retriever.invoke(question)
    answer = rag_chain.invoke(question)

    print(f"Question: {question}")
    print(f"Expected Answer: {expected_answer}")
    print(f"Answer: {answer}")

    if not any(phrase in answer.lower() for phrase in REFUSAL_PHRASES):
        pages = sorted({
            doc.metadata["page"] + 1
            for doc in source_docs
            if doc.metadata.get("page") is not None
        })
        print("Sources: pages", pages)

    print("-" * 40)         


