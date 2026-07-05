import streamlit as st
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

st.title("Chat with your PDF")
st.write("Upload a PDF and ask it questions.")

uploaded_file = st.file_uploader("Upload PDF", type="pdf")

if uploaded_file:
    # Save uploaded file temporarily so PyPDFLoader can read it
    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.read())

    loader = PyPDFLoader("temp.pdf")
    documents = loader.load()

    # Split into overlapping chunks — overlap preserves context across chunk boundaries
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = splitter.split_documents(documents)
    # Free, local embedding model — no API cost for this part
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    vectorstore = FAISS.from_documents(chunks, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    st.success(f"PDF loaded and split into {len(chunks)} chunks. Vector store ready.")

    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        api_key=os.environ.get("GROQ_API_KEY")
    )

    system_prompt = (
        "Use the given context to answer the question. "
        "If you don't know the answer based on the context, say you don't know. "
        "Keep the answer concise.\n\nContext: {context}"
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])

    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)

    query = st.text_input("Ask a question about the PDF:")

    if query:
        with st.spinner("Thinking..."):
            result = rag_chain.invoke({"input": query})
        st.write("### Answer")
        st.write(result["answer"])

        with st.expander("Source chunks used"):
            for doc in result["context"]:
                st.write(doc.page_content[:300] + "...")

    st.success(f"PDF loaded and split into {len(chunks)} chunks.")