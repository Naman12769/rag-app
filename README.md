# Evidence RAG — Retrieval-Augmented Generation Application

## 1. Project Overview

Evidence RAG is a Retrieval-Augmented Generation application that allows users to submit text, store document embeddings in a cloud-hosted vector database, and ask questions about the submitted content.

The application combines vector similarity search, Maximal Marginal Relevance (MMR), reranking and large language model generation to produce grounded answers with source citations.

## 2. Project Links

- Live Application: https://rag-app-sfik.vercel.app/
- GitHub Repository: https://github.com/Naman12769/rag-app
- Resume: https://drive.google.com/file/d/17NegHLIYcb47B0_hCSX7r7loHZeVkCgA/view?usp=sharing

## 3. Features

- Text ingestion through a web interface.
- Token-based document chunking with overlap.
- Google Gemini embeddings.
- Cloud-hosted Pinecone vector database.
- MMR-based document retrieval.
- Cohere document reranking.
- Gemini-based answer generation.
- Inline citations and source snippets.
- Handling of insufficient-context questions.
- Request latency measurement.
- Token usage and estimated cost reporting.

## 4. Technology Stack

| Component       | Technology                 |
| --------------- | -------------------------- |
| Frontend        | HTML, CSS, JavaScript      |
| Backend         | Python, FastAPI            |
| Vector Database | Pinecone                   |
| Embeddings      | Google Gemini Embeddings   |
| Retriever       | Maximal Marginal Relevance |
| Reranker        | Cohere Rerank              |
| LLM             | Google Gemini              |
| Tokenizer       | Tiktoken                   |
| Deployment      | Vercel                     |
| Version Control | GitHub                     |

## 5. System Architecture

### Document Ingestion Pipeline

```text
User Input
    |
    v
FastAPI Ingestion Endpoint
    |
    v
Token-Based Chunking
    |
    v
Google Embedding Model
    |
    v
Vector + Metadata
    |
    v
Pinecone Vector Database
```

### Question Answering Pipeline

```text
User Question
    |
    v
FastAPI Query Endpoint
    |
    v
Query Embedding
    |
    v
Pinecone Candidate Retrieval
    |
    v
MMR Document Selection
    |
    v
Cohere Reranking
    |
    v
Context and Citation Construction
    |
    v
Gemini LLM
    |
    v
Grounded Answer
    |
    v
Frontend
(Answer, Citations, Latency, Cost)
```

## 6. Vector Database Configuration — Track B

The application uses Pinecone as a managed cloud vector database.

| Parameter         | Configuration                      |
| ----------------- | ---------------------------------- |
| Database Provider | Pinecone                           |
| Index Name        | predusk-legacy                     |
| Index Type        | Dense vector                       |
| Dimensions        | 1024                               |
| Similarity Metric | Cosine                             |
| Deployment Type   | Serverless, if configured          |
| Cloud Provider    | Verify from Pinecone console       |
| Region            | Verify from Pinecone console       |
| Namespace         | User or session-specific namespace |

The embedding model must produce vectors with exactly 1024 dimensions to match the Pinecone index.

### Vector Record Structure

The following illustrates the intended vector record structure:

```json
{
  "id": "document-id-chunk-0",
  "values": [0.012, -0.034, 0.056],
  "metadata": {
    "text": "Original chunk content",
    "source": "Document name",
    "chunk_index": 0,
    "document_id": "document-id"
  }
}
```

The values array is shortened for readability. Actual vectors contain 1024 numerical values.

Metadata is stored alongside vectors to support source identification and citation generation.

### Upsert Strategy

Documents are divided into chunks, embedded and uploaded to Pinecone using upsert operations.

Each chunk receives a unique vector identifier. Reusing the same identifier within a namespace updates the existing vector rather than creating a separate record.

Namespaces are used to logically separate document collections.

## 7. Chunking Configuration

| Parameter          | Configuration        |
| ------------------ | -------------------- |
| Chunking Method    | Token-based chunking |
| Tokenizer          | cl100k_base          |
| Chunk Size         | 800 tokens           |
| Chunk Overlap      | 80 tokens            |
| Overlap Percentage | 10%                  |

Chunk overlap preserves information that may otherwise be lost at chunk boundaries.

Smaller chunks improve retrieval granularity, while larger chunks preserve more surrounding context.

## 8. Embedding Configuration

| Parameter          | Configuration                       |
| ------------------ | ----------------------------------- |
| Provider           | Google                              |
| Model              | gemini-embedding-001, if configured |
| Output Dimensions  | 1024                                |
| Document Task Type | RETRIEVAL_DOCUMENT, if configured   |
| Query Task Type    | RETRIEVAL_QUERY, if configured      |

Document chunks and user queries are converted into compatible embedding vectors for semantic similarity search.

## 9. Retrieval Configuration

The application uses Maximal Marginal Relevance to balance relevance and diversity.

| Parameter                         | Configuration |
| --------------------------------- | ------------- |
| Retrieval Method                  | MMR           |
| Initial Candidate Count (fetch_k) | 20            |
| Selected Documents (k)            | 5             |
| Lambda                            | 0.65          |
| Similarity Metric                 | Cosine        |

MMR reduces redundant information by considering both query relevance and similarity between previously selected documents.

## 10. Reranking Configuration

Cohere Rerank is used to evaluate the relevance of retrieved chunks to the original user question.

The reranker receives the question and candidate chunks and returns relevance scores.

The highest-ranked chunks are passed to the language model for answer generation.

The exact reranking model and final top_n value should match the backend configuration.

## 11. Answer Generation and Citations

The Gemini language model receives the user question and retrieved context.

Each context chunk is associated with a citation identifier.

Example answer:

MMR improves document diversity by reducing redundancy among retrieved chunks [1]. It balances relevance and diversity using a lambda parameter [2].

Example sources:

[1] MMR Documentation — Chunk 1

[2] MMR Documentation — Chunk 3

If the retrieved context does not contain sufficient information, the application returns an insufficient-context response rather than intentionally generating an unsupported answer.

## 12. Project Structure

```text
rag-app/
├── api/
│   └── index.py
├── public/
│   ├── index.html
│   ├── style.css
│   └── script.js
├── requirements.txt
├── vercel.json
├── .env.example
├── .gitignore
└── README.md
```

## 13. Local Setup Instructions

### Prerequisites

- Python
- Git
- Google Gemini API key
- Pinecone API key
- Cohere API key

### Step 1: Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/evidence-rag.git
cd evidence-rag
```

### Step 2: Create a virtual environment

```bash
python -m venv .venv
```

Activate on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Activate on Linux or macOS:

```bash
source .venv/bin/activate
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Configure environment variables

Create a `.env` file in the project root.

```env
GEMINI_API_KEY=your_gemini_api_key
PINECONE_API_KEY=your_pinecone_api_key
PINECONE_INDEX=predusk-legacy
PINECONE_HOST=your_pinecone_index_host
COHERE_API_KEY=your_cohere_api_key
```

API keys must not be committed to GitHub.

### Step 5: Run the backend

```bash
uvicorn api.index:app --reload
```

### Step 6: Access API documentation

```text
http://localhost:8000/docs
```

Access the frontend through its configured local serving method.

## 14. API Endpoints

| Method | Endpoint    | Description                             |
| ------ | ----------- | --------------------------------------- |
| POST   | /api/ingest | Ingest document text                    |
| POST   | /api/query  | Retrieve context and generate an answer |

## 15. Deployment on Vercel

1. Push the source code to GitHub.
2. Import the repository into Vercel.
3. Configure the project root directory.
4. Add the required environment variables.
5. Deploy the application.
6. Verify ingestion and query functionality.

Example Vercel configuration:

```json
{
  "rewrites": [
    {
      "source": "/api/(.*)",
      "destination": "/api/index.py"
    }
  ],
  "functions": {
    "api/index.py": {
      "maxDuration": 60
    }
  }
}
```

This configuration assumes file-based Python function routing.

## 16. Performance Monitoring

The application is intended to report:

- Total request latency.
- Input token count.
- Output token count.
- Estimated LLM cost.
- Retrieved source chunks.

Backend processing latency can be measured using Python's time.perf_counter().

End-to-end browser request latency can be measured using JavaScript's performance.now().

Cost estimates depend on the selected provider, model and applicable pricing. Estimated LLM cost does not necessarily include embedding, reranking or vector database charges.

## 17. Retrieval Evaluation

The following golden question-answer pairs can be used to evaluate retrieval against an ingested MMR reference document.

| Question                  | Expected Answer                                         |
| ------------------------- | ------------------------------------------------------- |
| What is MMR?              | A retrieval technique balancing relevance and diversity |
| Who introduced MMR?       | Jaime Carbonell and Jade Goldstein                      |
| What does lambda control? | The relevance-diversity trade-off                       |
| What is fetch_k?          | Initial number of candidate documents                   |
| Why is reranking used?    | To improve relevance ordering of retrieved documents    |

### Evaluation Metrics

Precision@K = Relevant retrieved chunks / Total retrieved chunks

Recall@K = Relevant retrieved chunks / Total relevant chunks

Actual evaluation requires manually identifying the relevant chunks for each golden question.

Evaluation results should be reported after executing the test cases. No measured evaluation results are claimed here.

## 18. Remarks

### Provider Limits

- Google Gemini API usage is subject to rate limits and model availability.
- Cohere reranking is subject to API quotas.
- Pinecone usage is subject to storage and request limits.
- Vercel serverless functions have execution duration and deployment size limits.
- A Pinecone connection timeout was encountered during local testing. The root cause was not confirmed.

### Design Trade-offs

- Pinecone was selected instead of a local vector database to provide persistent cloud-hosted storage suitable for serverless deployment.
- 1024-dimensional embeddings balance vector size and semantic representation.
- An 800-token chunk size with 10% overlap balances context preservation and retrieval granularity.
- MMR improves context diversity but introduces additional similarity calculations.
- Cohere reranking can improve relevance but adds latency and external API dependency.
- Serverless deployment simplifies infrastructure management but introduces cold starts and execution limits.
- Estimated token cost may differ from actual provider billing.

### Known Limitations

- Retrieval quality depends on the quality of document content and embeddings.
- Citation presence alone does not guarantee factual correctness.
- External provider outages can interrupt the pipeline.
- Large documents may require batch processing.
- Namespace separation alone is not a substitute for authentication and authorization.
- Request latency reporting must be verified before submission.

### Future Improvements

- Add PDF and DOCX ingestion.
- Add user authentication and authorization.
- Add request rate limiting.
- Implement hybrid keyword and semantic retrieval.
- Add embedding and query caching.
- Add automated retrieval evaluation.
- Add citation correctness and faithfulness evaluation.
- Implement retry handling for temporary provider failures.
- Add detailed latency monitoring for each pipeline stage.
- Improve cost estimation across all providers.

## 19. Conclusion

Evidence RAG demonstrates an end-to-end retrieval-augmented generation pipeline using cloud-hosted vector storage, semantic embeddings, diverse retrieval, reranking and citation-based answer generation.

The project is designed to demonstrate practical RAG architecture and the trade-offs involved in deploying an AI application using managed cloud services.
