import os
import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()
PDF_PATH = "A2019-35.pdf"

st.set_page_config(page_title="AI Legal Assistant", page_icon="⚖️")
st.title("⚖️ AI-Based Legal Assistant")
st.caption("Answers from the Consumer Protection Act, 2019, with page citations.")
st.warning("This is a legal information tool, not legal advice. Consult a qualified lawyer for your case.")


@st.cache_resource(show_spinner="Loading documents and building index...")
def build_pipeline():
    docs = PyPDFLoader(PDF_PATH).load()
    chunks = RecursiveCharacterTextSplitter(
        chunk_size=900, chunk_overlap=150
    ).split_documents(docs)

    emb = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    db = FAISS.from_documents(chunks, emb)
    retriever = db.as_retriever(search_kwargs={"k": 4})

    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
    prompt = ChatPromptTemplate.from_template("""
You are a legal information assistant. Answer ONLY using the context below.
If the answer is not in the context, say: "I could not find this in the provided documents."
Give the complete text of any definition or clause, do not cut it short.
Cite the page number(s) you used, like (Page 5).

Context:
{context}

Question: {question}

Answer:
""")
    chain = prompt | llm | StrOutputParser()
    pages = {d.metadata["page"]: d for d in docs}
    return retriever, chain, pages


retriever, chain, pages = build_pipeline()


def ask(question, top_hits=3):
    hits = retriever.invoke(question)
    wanted = []
    for h in hits[:top_hits]:
        p = h.metadata["page"]
        for q in (p, p + 1):  # retrieved page + next page
            if q in pages and q not in wanted:
                wanted.append(q)
    wanted.sort()
    context = "\n\n".join(
        f"[Page {pages[q].metadata['page_label']}]\n{pages[q].page_content}"
        for q in wanted
    )
    answer = chain.invoke({"context": context, "question": question})
    return answer, wanted


if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            with st.expander("Source pages"):
                for q in m["sources"]:
                    st.markdown(f"**Page {pages[q].metadata['page_label']}**")
                    st.text(pages[q].page_content[:1500])

question = st.chat_input("Ask a question about the Consumer Protection Act, 2019")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching the Act..."):
            answer, sources = ask(question)
        st.markdown(answer)
        with st.expander("Source pages"):
            for q in sources:
                st.markdown(f"**Page {pages[q].metadata['page_label']}**")
                st.text(pages[q].page_content[:1500])

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )