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

print(len(data), "pages loaded")
print(len(docs), "chunks created")
print(docs[0].page_content)