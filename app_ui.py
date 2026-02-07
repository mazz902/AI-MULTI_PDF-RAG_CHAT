import streamlit as st
import os
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

st.set_page_config(page_title="AI Multi-PDF Chat", page_icon="📚", layout="wide")
st.title("🤖 Your Intelligent Assistant for PDF Files")
st.markdown("Upload your files once, and ask as many questions as you like!")

@st.cache_resource
def initialize_models():
    st.info("🔄 Loading artificial intelligence engines... Please wait.")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    llm = OllamaLLM(model="llama3.2", base_url="http://host.docker.internal:11434")   
    return embeddings, llm

embeddings_model, llm_model = initialize_models()

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

with st.sidebar:
    st.header("📂 File Management")
    uploaded_files = st.file_uploader("Upload your PDF files here", type="pdf", accept_multiple_files=True)
    
    if uploaded_files:
        if st.button("Analyze Files ⚙️"):
            all_docs = []
            with st.spinner("Processing documents into intelligent data..."):
                for uploaded_file in uploaded_files:
                    temp_path = f"temp_{uploaded_file.name}"
                    with open(temp_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    
                    loader = PyPDFLoader(temp_path)
                    all_docs.extend(loader.load())
                    
                    os.remove(temp_path)
                
                text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
                splits = text_splitter.split_documents(all_docs)
                
                st.session_state.vectorstore = Chroma.from_documents(
                    documents=splits, 
                    embedding=embeddings_model
                )
                st.success(f"✅ Successfully analyzed {len(uploaded_files)} files!")

if st.session_state.vectorstore:
    st.divider()
    user_query = st.chat_input("Ask anything about the files...")

    if user_query:
        retriever = st.session_state.vectorstore.as_retriever(search_kwargs={"k": 5})
        template = """Answer the question based only on the following context:
        {context}
        
        Question: {question}
        """
        prompt = ChatPromptTemplate.from_template(template)
        
        rag_chain = (
            {"context": retriever, "question": RunnablePassthrough()}
            | prompt
            | llm_model
            | StrOutputParser()
        )

        with st.chat_message("user"):
            st.write(user_query)
        
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response = rag_chain.invoke(user_query)
                st.write(response)
else:
    st.warning("👈 Please upload one or more PDFs and click 'Analyze Files' to begin.")