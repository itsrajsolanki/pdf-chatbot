import streamlit as st
from langchain_ollama import ChatOllama
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_classic.chains import RetrievalQA

st.set_page_config(page_title="PDF Question Answering with Ollama and Chroma", page_icon="📄")

st.title("PDF Question Answering with Ollama and Chroma")
uploaded_file = st.file_uploader("Upload a PDF file", type="pdf")
if uploaded_file:
  with open("temp.pdf", "wb") as f:
    f.write(uploaded_file.read())
    
  loader=PyPDFLoader("temp.pdf")
  documents=loader.load()
    
  spliter=RecursiveCharacterTextSplitter(chunk_size=500,chunk_overlap=50)
  chunks=spliter.split_documents(documents)
    
  embedding=OllamaEmbeddings(model="nomic-embed-text")
    
  db=Chroma.from_documents(chunks,
                           embedding,
                           persist_directory="chroma_db")
  db.persist()
  retriever=db.as_retriever(
    search_type="mmr",
    search_kwargs={"k":3,"fetch_k":10}
  )
  llm=ChatOllama(model="phi3",
                 temparature=0,
                 streaming=True)
    
  qa=RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff")
    
  query=st.text_input("Ask a question about the PDF:")
  if query:
        result=qa.run(query)
        st.write("Answer:")
        st.write(result)