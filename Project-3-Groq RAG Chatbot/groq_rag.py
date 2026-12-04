from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
import streamlit as st

from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader


# Load local secrets and configuration from .env; keep this file out of Git.
load_dotenv()

# The Groq-hosted language model generates answers from the retrieved PDF text.
model = ChatGroq(model="openai/gpt-oss-20b")

# The context and question are filled in by the retrieval chain for each query.
# This prompt asks the model to answer only from the retrieved document context.
prompt = ChatPromptTemplate.from_template(
    """Answer from the following context only.
Please provide the most accurate results based on the context only
{context}

Question: {input} """
)


def generate_embeddings():
    """Load PDFs, split them into chunks, and store embeddings in a Chroma vector store."""
    # Streamlit reruns this script after UI interactions. Keep the vector store
    # in session state so it is only rebuilt once during the current session.
    if "vectors" not in st.session_state:
        # Ollama creates a vector representation for each text chunk.
        st.session_state.embeddings = OllamaEmbeddings(model="nomic-embed-text")

        # Read PDF files from the project's local data folder.
        st.session_state.loader = DirectoryLoader(path='data',glob='*.pdf',loader_cls=PyPDFLoader)
        st.session_state.docs = st.session_state.loader.load()

        # Split long documents into overlapping passages so retrieval can find
        # relevant sections without losing nearby context at chunk boundaries.
        st.session_state.splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=200
        )
        st.session_state.splitted = st.session_state.splitter.split_documents(
            st.session_state.docs
        )

        # Stop here if the folder is empty or no readable text was extracted.
        if not st.session_state.splitted:
            st.warning(
                "No readable text found in PDFs. Check the folder path and make sure the PDFs are not scanned images."
            )
            return

        # Save chunks and their embeddings in a local persistent Chroma database.
        st.session_state.vectors = Chroma.from_documents(
            documents=st.session_state.splitted,
            embedding=st.session_state.embeddings,
            persist_directory="./chroma_db",
        )
        st.write("Vector Database is Ready !")


# Streamlit UI: first prepare the searchable document index, then accept questions.
st.title("Groq LPU RAG CHATBOT")

st.write(
    "Please CLICK the BUTTON below to ADD Embeddings of your Personal Data"
)

if st.button("Generate Embeddings"):
    generate_embeddings()

user_prompt = st.text_input("Enter your Query From the Uploaded Document")

if st.button("Answer"):
    if "vectors" not in st.session_state:
        st.error("Please generate embeddings first.")
    elif user_prompt:
        # The document chain combines retrieved passages with the prompt;
        # the retrieval chain finds those passages and supplies them to the model.
        document_context = create_stuff_documents_chain(model, prompt)
        retriever = st.session_state.vectors.as_retriever()
        retrieved_data = create_retrieval_chain(retriever, document_context)

        # Search relevant chunks and generate an answer for this question.
        response = retrieved_data.invoke({"input": user_prompt})

        st.write("*** ANSWER ***")
        st.write(response["answer"])

        # Display retrieved source chunks for transparency
        with st.expander("Context From The Documents: "):
            if "context" in response:
                for i, doc in enumerate(response["context"]):
                    st.write(doc.page_content)
                    st.write("-----------------------------")