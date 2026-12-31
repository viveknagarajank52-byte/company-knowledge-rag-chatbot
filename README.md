# Company Knowledge Chatbot

## Problem

Company policies and reference material are often stored in PDFs. Finding the
right information across those documents can take time.

## Solution

Company Knowledge Chatbot is a Streamlit application that lets a user add a PDF
to a Pinecone vector index and ask questions about the indexed content. It uses
Hugging Face embeddings for document retrieval and a Groq-hosted chat model to
generate answers from the retrieved context.

## System Overview

- Upload a PDF and click **Ingest PDF** to add its text to the configured
  Pinecone index.
- Extract text from the PDF, split it into 100-character chunks with 25
  characters of overlap, and create embeddings with `all-MiniLM-L6-v2` by
  default.
- Search the index for up to 3 relevant chunks when a user asks a question.
- Ask the configured Groq model to answer using the retrieved context. If the
  answer is not in that context, the model is instructed to say “I don't know.”
- Enter `bye` to end the current chat session. This does not stop the Streamlit
  server; stop the server separately with **Ctrl+C** in its terminal.

## Prerequisites

- Python 3.12 is recommended. The source uses Python 3.10+ syntax.
- Internet access for the Groq API, Pinecone, and the initial embedding model
  download.
- API keys for Groq and Pinecone (see [Get Your API Keys](#get-your-api-keys)).
- In `.env`, set `PINECONE_INDEX_NAME` to the index you want to use, or omit it
  to use the default `rag-demo1`. The application creates the selected index
  during the first PDF ingestion if it does not exist in the Pinecone project
  associated with `PINECONE_API_KEY`. Existing indexes must have a vector
  dimension compatible with the configured embedding model.

### Get Your API Keys

1. **Groq API key**
   - Create a key in the [Groq Console](https://console.groq.com/keys).
   - Store it as `GROQ_API_KEY` in your local `.env` file.
2. **Pinecone API key**
   - Create a key in the [Pinecone console](https://app.pinecone.io/).
   - Store it as `PINECONE_API_KEY` in your local `.env` file.

## Setup

### 1. Clone the repository

```shell
git clone "https://github.com/viveknagarajank52-byte/company-knowledge-rag-chatbot.git"
cd "<REPOSITORY>"
```
Run the `cd` command from the directory where you want the project folder created.

### 2. Open a terminal in the project directory

Use the cloned directory containing `app.py`, `rag.py`, and `requirements.txt`.

### 3. Create and activate a virtual environment

On Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

On Windows Command Prompt:

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
```

On macOS or Linux:

```shell
python3.12 -m venv .venv
source .venv/bin/activate
```

### 4. Install dependencies

```shell
python -m pip install -r requirements.txt
```

### 5. Configure environment variables

Create a `.env` file in the project directory and add your keys:

```dotenv
GROQ_API_KEY=your_groq_api_key
PINECONE_API_KEY=your_pinecone_api_key
```

Optional settings and their defaults:

| Variable | Default | Description |
| --- | --- | --- |
| `PINECONE_INDEX_NAME` | `rag-demo1` | Pinecone index used for ingestion and retrieval |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Hugging Face sentence-embedding model |
| `CHAT_MODEL` | `openai/gpt-oss-20b` | Chat model requested from Groq |
| `GROQ_BASE_URL` | `https://api.groq.com/openai/v1` | OpenAI-compatible Groq API endpoint |
| `PINECONE_CLOUD` | `aws` | Cloud provider used when creating an index |
| `PINECONE_REGION` | `us-east-1` | Region used when creating an index |

The default index for this application is `rag-demo1`. You can use another
Pinecone project/database and index to suit your requirements: set
`PINECONE_API_KEY` to a key for that project and set
`PINECONE_INDEX_NAME=your-index-name` in `.env`. If `PINECONE_INDEX_NAME` is
omitted, the application uses `rag-demo1`. If the selected index does not yet
exist, the app attempts to create it during PDF ingestion using the configured
`PINECONE_CLOUD` and `PINECONE_REGION`.

Do not commit `.env` or its API keys to source control.

## Run the Application

From the project directory, start Streamlit:

```shell
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in a browser. The first
startup may take longer while the embedding model loads or downloads.

## Use the Application

1. Choose a PDF and click **Ingest PDF**. Wait for the success message before
   asking questions about it.
2. Ask a question in the chat input. The application retrieves up to 3 relevant
   text chunks from Pinecone and sends all of them to the chat model as context.
3. Enter `bye` to end the chat for the current session. The browser tab and
   Streamlit server remain open; press **Ctrl+C** in the terminal to stop the
   server.

The ingestion module can also be run from a terminal:

```shell
python rag.py path/to/document.pdf
```

## Sample Output

The screenshot below shows a PDF uploaded to the app and a question answered
using retrieved document context.

![Company Knowledge Chatbot sample output](assets/sample-output.png)

## Chunking and Retrieval Tuning

The current settings are in `rag.py`:

| Setting | Default | What it controls |
| --- | --- | --- |
| `chunk_size` | 100 characters | Approximate size of each text chunk created during PDF ingestion |
| `chunk_overlap` | 25 characters | Text repeated between neighboring chunks to preserve boundary context |
| `k` | 3 | Maximum number of relevant chunks retrieved and sent to the chat model |

Adjust these values to suit the documents and questions in your use case:

- Increase `chunk_size` when answers need more surrounding context; decrease it
  when smaller, more focused passages are easier to retrieve.
- Increase `chunk_overlap` when important details may cross chunk boundaries.
  Keep it smaller than `chunk_size` to avoid excessive repeated text.
- Increase `k` when an answer may depend on several passages; decrease it when
  you want a smaller, more focused context. Larger values can add irrelevant
  text and increase prompt size.

`chunk_size` and `chunk_overlap` apply during ingestion, so changing them does
not alter PDFs already stored in Pinecone. Re-ingest those documents using a
clean or otherwise appropriate index to apply new chunk settings. Changing `k`
affects retrieval immediately and does not require re-ingestion.

## Project Structure

- `app.py` — Streamlit upload and chat interface
- `rag.py` — PDF ingestion, Pinecone setup, retrieval, and answer generation
- `requirements.txt` — Python dependencies
- `.env` — Local API keys and optional configuration (not committed)

## Limitations

- PDFs must contain extractable text. Scanned/image-only documents need OCR,
  which this project does not currently perform.
- Retrieval returns up to 3 chunks per question by default. Relevant
  information may still be missed if it is split across chunks or the chosen
  chunking settings do not fit the documents.
- The model is instructed to use the retrieved context, but generated answers
  can still be incomplete or incorrect. Verify important information against
  the source PDF.
- Groq API access and Pinecone free or trial plans may have usage, rate, or
  storage limits and may expire. Provider terms and model availability can
  change; check current terms. Reaching a limit or losing access to a model or
  index can interrupt ingestion and chat, so these plans may not be suitable
  for production use.
- Uploading the same PDF more than once is not detected and can add duplicate
  vectors to the index.
- The local Streamlit server is intended for development. For hosted use,
  configure `GROQ_API_KEY` and `PINECONE_API_KEY` as secure environment
  variables on the hosting platform; do not publish `.env`.
