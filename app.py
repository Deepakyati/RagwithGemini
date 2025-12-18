from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, HumanMessagePromptTemplate


from dotenv import load_dotenv
import streamlit as st
import os
load_dotenv()

#st.title("RAG with Gemini-2.5")

loader = PyPDFLoader("attention.pdf")
docs = loader.load()

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
text = text_splitter.split_documents(docs)

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
vector = embeddings.embed_query("hello, world!")

vectorstore = Chroma.from_documents(documents =text, embedding=GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001"))

retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k":10})

retriver_docs = retriever.invoke("What is attention mechanism?")

llm = GoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2, max_output_tokens=None)

system_prompt=(

    "you are an expert in the field of machine learning. "
    "use the following context to answer the users question in detail. "
    "if you don't know the answer, just say you don't know. "
    "answer coincisely. "
)

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt), ("user","{text}")
])
chain = prompt | llm    
result=chain.invoke({"text":"Explain attention mechanism in detail?"})
print(result["answer"])



