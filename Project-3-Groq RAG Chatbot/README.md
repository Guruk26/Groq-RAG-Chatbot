# Groq RAG Chatbot for PDF Documents

A retrieval-augmented generation (RAG) chatbot built with Streamlit. Ask
questions about PDF documents in your local `data` folder. The app searches
those documents for relevant passages and sends the passages, along with your
question, to a Groq-hosted language model to generate a context-grounded
response.

Document processing and answer generation use separate models:

- **Ollama `nomic-embed-text`** converts document passages into embeddings for
  semantic search.
- **Groq `openai/gpt-oss-20b`** generates a natural-language answer from the
  retrieved passages.

The Chroma vector database is stored locally in `chroma_db`. Your PDFs and
Groq API key are not intended to be uploaded to the repository.

## What this project does

The app provides a simple interface for asking questions about your own PDF
content without manually searching through every page. For each question, it
retrieves relevant text chunks and provides those chunks to the language model
as context. The answer and retrieved context are both shown in the Streamlit
interface so you can review the source text used.

This project demonstrates a basic RAG pipeline: document loading, text
chunking, embedding generation, vector storage, similarity retrieval, and
language-model response generation.

## Features

- Loads PDF documents from the local `data` directory.
- Splits document text into chunks of 1,000 characters with 200 characters of
  overlap to preserve context between neighboring chunks.
- Creates embeddings locally with Ollama's `nomic-embed-text` model.
- Stores embeddings in a persistent local Chroma database.
- Retrieves relevant document passages for a user's question.
- Generates answers with Groq's `openai/gpt-oss-20b` model using a prompt that
  instructs it to answer from the retrieved context.
- Displays the retrieved passages alongside the answer for reference.
- Keeps the API key in a local `.env` file rather than in source code.

## How the RAG pipeline works

### Prepare the document index

1. Add readable PDF files to `data`.
2. Select **Generate Embeddings** in the app.
3. LangChain's PDF loader extracts text from the PDFs.
4. The text splitter creates overlapping chunks.
5. Ollama converts each chunk to an embedding.
6. Chroma stores the chunks and embeddings in `chroma_db` for retrieval.

### Ask a question

1. Enter a question in the app and select **Answer**.
2. Chroma's retriever searches for document chunks relevant to the question.
3. LangChain combines the retrieved chunks with the question and the prompt.
4. The Groq chat model generates an answer based on that context.
5. The app displays the answer and the retrieved passages.

The index is prepared when **Generate Embeddings** is selected. If the app
reports that no readable text was found, check that PDFs are present in `data`
and contain selectable text rather than scanned page images.

## Technology

| Component | Purpose |
| --- | --- |
| Python | Application language |
| Streamlit | Web interface |
| LangChain | Document processing and retrieval chain |
| Groq | Hosted chat model for answer generation |
| Ollama | Local embedding model runtime |
| `nomic-embed-text` | Embeds document chunks for semantic search |
| Chroma | Local vector database |
| PyPDF | Extracts text from PDF files |

## Project structure

```text
Project-3-Groq-RAG-Chatbot/
├── data/                 # Add local PDF documents here (PDFs are gitignored)
├── chroma_db/            # Locally persisted vector database (gitignored)
├── groq_rag.py           # Streamlit application and RAG pipeline
├── requirements.txt      # Python dependencies
├── .env                  # Local Groq API key (gitignored; create yourself)
├── .gitignore            # Excludes secrets and generated/local files
└── README.md
```

## Requirements

- Python 3.10 or later
- A [Groq API key](https://console.groq.com/keys)
- [Ollama](https://ollama.com/) installed and running locally
- PDF documents containing readable text

## Setup and run

Open PowerShell in the project directory and create a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Download the embedding model used by the app:

```powershell
ollama pull nomic-embed-text
```

Create a `.env` file in the project directory with your Groq API key:

```text
GROQ_API_KEY=your_groq_api_key
```

Add PDF files you are authorized to use to `data`, then start the app:

```powershell
streamlit run groq_rag.py
```

In the browser, select **Generate Embeddings** and wait for the vector database
to be ready. Then enter a question and select **Answer**.

## Configuration

The current model names and chunking settings are set in `groq_rag.py`:

- Groq chat model: `openai/gpt-oss-20b`
- Ollama embedding model: `nomic-embed-text`
- Chunk size: 1,000 characters
- Chunk overlap: 200 characters
- PDF input folder: `data`
- Chroma persistence folder: `chroma_db`

If you change the embedding model, regenerate the document embeddings with that
same model before querying the index.

## Limitations

- Scanned/image-only PDFs may not provide extractable text. OCR is not currently
  part of this project.
- Answers depend on the quality and relevance of the extracted text and
  retrieved passages. Verify important information against the source
  documents.
- A Groq API key and network access are required to generate answers.
- Ollama must be installed, running, and have the selected embedding model
  available.
- The vector database is local application data and is intentionally excluded
  from Git; it can be regenerated from your PDFs.
