# PhotonicsRAG – AI-Powered Photonics Document Assistant

## 1. Project Overview

PhotonicsRAG is an AI-powered Retrieval-Augmented Generation (RAG) application designed to answer questions using photonics-related technical documents.

It combines semantic search, keyword-based retrieval, and Large Language Model (LLM) integration to generate context-grounded answers with source document and page references.

The project demonstrates practical AI Engineering concepts, including document processing, vector databases, hybrid retrieval, LLM integration, hallucination mitigation, API development, containerization, automated testing, and monitoring.

## 2. Key Features

- **PDF Document Processing:** Extracts text from photonics-related PDF documents and divides it into manageable chunks.
- **Semantic Search:** Uses vector embeddings to retrieve contextually relevant information.
- **Keyword Retrieval:** Uses BM25 to identify relevant document content through keyword matching.
- **Hybrid Retrieval:** Combines semantic and keyword retrieval using Reciprocal Rank Fusion (RRF).
- **Vector Database:** Stores document embeddings and metadata using ChromaDB.
- **LLM Integration:** Uses Google Gemini to generate answers based on retrieved document context.
- **Retrieval Confidence Scoring:** Evaluates retrieval confidence before answer generation.
- **Hallucination Mitigation:** Uses context-grounded generation and low-confidence detection to reduce unsupported answers.
- **Fallback Handling:** Returns an “I don't know” style response when sufficient information cannot be found in the indexed documents.
- **Source References:** Provides source document names and page references to help users verify answers.
- **FastAPI Backend:** Provides an API for processing user questions.
- **Streamlit Interface:** Provides an interactive user interface.
- **Demo Security:** Includes password protection and a question limit for the demonstration interface.
- **Docker Support:** Provides containerization for the application.
- **Automated Testing:** Uses Pytest to validate application functionality.
- **Continuous Integration:** Uses GitHub Actions to automate testing and Docker image builds.
- **Public Demo:** Supports temporary public access through Cloudflare Quick Tunnel.

## 3. System Architecture

```text
         Photonics PDF Documents
                   |
                   v
          PDF Text Extraction
                   |
                   v
             Text Chunking
                   |
                   v
          Embedding Generation
                   |
                   v
          ChromaDB Vector Store
                   |
          +--------+--------+
          |                 |
          v                 v
   Semantic Retrieval   BM25 Retrieval
          |                 |
          +--------+--------+
                   |
                   v
          Hybrid Retrieval
                   |
          Reciprocal Rank
             Fusion (RRF)
                   |
                   v
          Confidence Evaluation
                   |
             +-----+-----+
             |           |
             v           v
       Sufficient     Insufficient
        Context         Context
             |           |
             v           v
       Gemini LLM     Fallback
       Generation    "I don't know"
             |
             v
       Source References
             |
             v
        FastAPI Backend
             |
             v
       Streamlit Interface
```

## 4. Technologies Used

| Category | Technology |
|---|---|
| Programming Language | Python |
| LLM | Google Gemini |
| Embedding Model | all-MiniLM-L6-v2 |
| Vector Database | ChromaDB |
| Keyword Retrieval | BM25 |
| Hybrid Retrieval | Reciprocal Rank Fusion (RRF) |
| Backend | FastAPI |
| Frontend | Streamlit |
| Containerization | Docker |
| Testing | Pytest |
| Continuous Integration | GitHub Actions |
| Public Demo Tunnel | Cloudflare Quick Tunnel |
| Monitoring and Visualization | Prometheus and Grafana |

## 5. Project Structure

```text
PhotonicsRAG/
├── app/
│   ├── api.py
│   ├── main.py
│   ├── chunking/
│   │   └── text_chunker.py
│   ├── embeddings/
│   │   └── embedding_generator.py
│   ├── evaluation/
│   │   └── answer_evaluator.py
│   ├── generation/
│   │   └── prompt_builder.py
│   ├── llm/
│   │   └── gemini_service.py
│   ├── loaders/
│   │   └── pdf_loader.py
│   └── retrieval/
│       ├── hybrid_retriever.py
│       └── retriever.py
├── ui/
│   └── app.py
├── documents/
│   └── Photonics PDF documents
├── data/
│   ├── raw/
│   │   └── extracted_pages.csv
│   ├── processed/
│   │   └── chunks.csv
│   └── chroma_db/
│       └── ChromaDB files
├── vector_db/
│   └── ChromaDB files
├── evaluation/
│   ├── answer_quality_evaluation.py
│   ├── evaluate_answers.py
│   ├── evaluate_retrieval.py
│   ├── robustness_evaluation.py
│   └── Evaluation datasets and results
├── tests/
│   └── test_api.py
├── .github/
│   └── workflows/
│       └── ci.yml
├── Dockerfile
├── Dockerfile.ui
├── docker-compose.yml
├── requirements.txt
├── requirements-docker.txt
├── requirements-ui.txt
├── .dockerignore
├── .gitignore
└── README.md
```

## 6. How the Application Works

1. **PDF Loading:** Photonics PDF documents are loaded into the application.
2. **Text Extraction and Chunking:** Text is extracted from the PDFs and divided into smaller, manageable chunks.
3. **Embedding Generation:** Text chunks are converted into vector embeddings using the all-MiniLM-L6-v2 embedding model.
4. **Vector Storage:** Embeddings and associated metadata are stored in ChromaDB.
5. **User Query:** A user submits a question through the Streamlit interface, which communicates with the FastAPI backend.
6. **Hybrid Retrieval:** The retrieval system performs semantic search and BM25 keyword search to identify relevant document chunks.
7. **Result Fusion:** Results from both retrieval methods are combined using Reciprocal Rank Fusion (RRF).
8. **Confidence Evaluation:** The application evaluates retrieval confidence to determine whether sufficient relevant context has been retrieved.
9. **Answer Generation:** If sufficient context is available, Gemini generates an answer grounded in the retrieved document content.
10. **Fallback Handling:** If the retrieved information is insufficient, the application returns a fallback response rather than generating an unsupported answer.
11. **Source References:** The answer is presented with references to the source documents and page numbers.

## 7. Running the Application Locally

### Prerequisites

- Python 3.11
- Git
- A Google Gemini API key
- Required project dependencies

### Step 1: Clone the Repository

```powershell
git clone https://github.com/MeghA-fn/Photonics-RAG-project-2-.git
cd Photonics-RAG-project-2-
```

### Step 2: Create and Activate a Virtual Environment

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution, use an appropriate user-level execution policy setting or activate the environment from Command Prompt instead. Do not change system-wide security settings just for this project.

### Step 3: Install Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4: Configure Environment Variables

Create a `.env` file in the project root directory and add your Gemini API key:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Do not commit the `.env` file or expose API keys on GitHub. Use your own API key in place of the example value.

### Step 5: Start the FastAPI Backend

In the first PowerShell terminal, from the project root with the virtual environment activated, run:

```powershell
python -m uvicorn app.api:app --host 127.0.0.1 --port 8000
```

- API address: `http://127.0.0.1:8000`
- API documentation: `http://127.0.0.1:8000/docs`

Keep this terminal running.

### Step 6: Start the Streamlit Interface

Open a second PowerShell terminal with the project directory as its working directory. If you use VS Code, open the project folder first and then select **Terminal > New Terminal**. Confirm that the terminal is at the repository root before running:

```powershell
.\\venv\\Scripts\\Activate.ps1
```

Set the API URL:

```powershell
$env:API_URL = "http://127.0.0.1:8000"
```

Set the demo password used by the password-protected interface:

```powershell
$env:PHOTONICSRAG_DEMO_PASSWORD = "your_demo_password"
```

Replace the example password with a strong password of your own. Do not publish it or include it in this README.

Start Streamlit:

```powershell
python -m streamlit run ui/app.py --server.address 127.0.0.1 --server.port 8501
```

Open the application in your browser:

`http://127.0.0.1:8501`

Keep both the FastAPI and Streamlit terminals running while using the application.

## 8. API Usage

The application provides an `/ask` endpoint for submitting questions.

**Example request body:**

```json
{
  "question": "What is stimulated emission?"
}
```

The API processes the question through the hybrid retrieval pipeline, combining semantic search and BM25 keyword search using Reciprocal Rank Fusion (RRF). When relevant information is found, the response includes the answer, retrieval confidence score, and source document references with page numbers. If sufficient information is unavailable, the API returns a fallback response.

## 9. Hallucination Mitigation and Reliability

A key objective of PhotonicsRAG is to reduce unsupported responses and improve answer reliability.

The application uses:

- **Hybrid Retrieval:** Combines semantic search and BM25 keyword search to improve the selection of relevant context.
- **Retrieval Confidence Scoring:** Evaluates retrieval quality using semantic similarity, Reciprocal Rank Fusion (RRF) scores, and retrieval agreement.
- **Context-Grounded Answer Generation:** Generates answers using retrieved passages from the indexed photonics documents.
- **Insufficient Context Handling:** Returns a fallback response when relevant information is unavailable rather than generating an unsupported answer.
- **Source References:** Provides source document names and page numbers to support answer verification.

These techniques help mitigate hallucinations but cannot eliminate them completely. Retrieval confidence is an indicator of retrieval quality; it does not guarantee that a generated answer is factually correct.

## 10. Testing and Continuous Integration

The project uses **Pytest** for automated testing.

Run the tests locally from the project root:

```powershell
python -m pytest tests/ -v
```

GitHub Actions is configured to run the Continuous Integration (CI) workflow when code is pushed to the `main` branch or when a pull request targets `main`.

The CI workflow includes:

- Installing project dependencies.
- Running automated API tests using Pytest.
- Verifying the availability of processed RAG artifacts, including document chunks and ChromaDB files.
- Building the FastAPI backend Docker image.
- Building the Streamlit UI Docker image.

**Deployment status:** The application has been run locally and demonstrated through a temporary Cloudflare Quick Tunnel. Automated Continuous Deployment (CD) to a permanent hosting platform has not yet been implemented.

## 11. Security Considerations

- The FastAPI and Streamlit services are configured to listen on localhost during local demonstrations.
- The demo interface includes password-based access protection.
- A question limit helps control demo usage and reduce excessive requests.
- The Gemini API key is supplied through an environment variable and should not be hardcoded or committed to the repository.
- Temporary public access through Cloudflare Quick Tunnel should be stopped when the demonstration is finished.
- Anyone with the public demo URL may attempt to access the interface, so the demo password must remain private.

**Note:** These measures provide basic protection for a demonstration environment and are not a substitute for a comprehensive production security setup. Environment variables help keep secrets out of source code, but they must still be handled carefully.

## 12. Future Improvements

- Implement automated Continuous Deployment (CD) to streamline application deployment.
- Integrate additional LLM providers and implement reliable fallback mechanisms.
- Improve retrieval evaluation, answer quality assessment, and confidence calibration.
- Expand the photonics document collection to cover additional research topics.
- Further enhance monitoring and observability using Prometheus and Grafana.
- Deploy the application to a stable hosting environment with appropriate security and scalability measures.

## 13. Project Objective

PhotonicsRAG demonstrates how Retrieval-Augmented Generation (RAG) can be applied to a specialized scientific domain to make technical document collections more accessible through natural-language question answering.

The project combines scientific domain knowledge with practical AI Engineering concepts, including document processing, hybrid information retrieval, LLM integration, API development, containerization, automated testing, and monitoring.

It showcases the practical application of AI Engineering and MLOps principles in building a domain-specific question-answering system.

---

**Project:** PhotonicsRAG

**Domain:** Artificial Intelligence, Retrieval-Augmented Generation, and Photonics

**Focus:** AI Engineering Portfolio Project