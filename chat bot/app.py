import os
import streamlit as st
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain.embeddings import OpenAIEmbeddings
from langchain.chat_models import ChatOpenAI
from langchain.chains import RetrievalQA

# Load your OpenAI API key
openai_key = st.secrets["OPENAI_API_KEY"]


# Streamlit UI
st.title("📘 Fact Check Chatbot")
uploaded_file = st.file_uploader("Upload a book (PDF)", type=["pdf"])

if uploaded_file is not None:
    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.read())

    # Load and split PDF
    loader = PyPDFLoader("temp.pdf")
    pages = loader.load_and_split()
    
    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = text_splitter.split_documents(pages)

    # Create vector store
    embeddings = OpenAIEmbeddings(openai_api_key=openai_key)
    vectorstore = FAISS.from_documents(chunks, embeddings)

    # Set up Retrieval QA
    qa_chain = RetrievalQA.from_chain_type(
        llm=ChatOpenAI(openai_api_key=openai_key),
        chain_type="stuff",
        retriever=vectorstore.as_retriever()
    )

    # Chat input
    user_query = st.text_input("Ask a question from this book:")
    if user_query:
        response = qa_chain.run(user_query)
        st.markdown("### ✅ Answer:")
        st.write(response)
