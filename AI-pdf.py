import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# إعداد المسارات
DB_PATH = "./db_storage"
PDF_PATH = "data.pdf" 


embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

if os.path.exists(DB_PATH):
    print("✨ Loading existing Vector Store... (Fast Mode)")
    vectorstore = Chroma(persist_directory=DB_PATH, embedding_function=embeddings)
else:
    print("⏳ Building new Vector Store... (Wait a moment)")
    loader = PyPDFLoader(PDF_PATH)
    docs = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(docs)
    vectorstore = Chroma.from_documents(
        documents=splits,
        embedding=embeddings,
        persist_directory=DB_PATH
    )


retriever = vectorstore.as_retriever(search_kwargs={"k": 3}) 
llm = OllamaLLM(model="llama3.2", base_url="http://host.docker.internal:11434")

template = """Answer the question strictly using provided context. If information is not there , say you don't know. context:{context}

Question: {question}
Answer:"""
prompt = ChatPromptTemplate.from_template(template)

rag_chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)


question = "What is the insurance policy number and where exactly is the office located?"
print("\n🤖 AI is thinking...")
print(rag_chain.invoke(question))