# SuperAI-SS-6-RAG-MiniHackathon
This repository contains a Retrieval-Augmented Generation (RAG) system developed for the FahMai electronics store question-answering challenge. The project explores different retrieval strategies, LLM selection, and reranking techniques to improve the accuracy of answers generated from the provided knowledge base. It was originally developed for the SuperAI SS 6 RAG MiniHackathon.
## Project overview 
The goal of this project was to build a RAG pipeline that retrieves relevant information from a knowledge base and uses a Large Language Model (LLM) to answer multiple-choice questions.
Rather than relying on a single retrieval approach, I experimented with different retrieval methods, evaluated their performance through Kaggle submissions, and continued improving the selected approach.
## Pipeline architecture
```text
                      118 Markdown Docs
                              │
                              ▼
 RecursiveCharacterTextSplitter (chunk_size=256, overlap=50)
   + Filename Metadata Injection ("ชื่อสินค้า/หมวดหมู่: <name>")
                   (2,225 enriched chunks)
                              │
              ┌───────────────┴───────────────┐
              ▼                               ▼
       Dense Retrieval                Sparse Retrieval
   (BAAI/bge-m3, 1024-dim)      (PyThaiNLP newmm + BM25Okapi)
  Top-30 Cosine Similarity          Top-30 Keyword Scores
              └───────────────┬───────────────┘
                              ▼
              Reciprocal Rank Fusion (RRF, k=60)
                      Top-15 Candidates
                              │
                              ▼
       Cross-Encoder Reranker (BAAI/bge-reranker-v2-m3)
                      Top-5 Best Chunks
                              │
                              ▼
      ThaiLLM API (KBTG, temp=0) + Grounded Thai Prompt
                              │
                              ▼
        CoT (<think>) Stripping & Regex Answer Parser
                              │
                              ▼
                       submission.csv
```

## Key features and upgrades over baseline
- **Structure-Aware Chunking & Metadata Injection**: Uses `LangChain's RecursiveCharacterTextSplitter` (["\n\n", "\n", " ", ""]) to avoid cutting sentences mid-thought, and prepends the cleaned filename (`ชื่อสินค้า/หมวดหมู่`) to every chunk so entity context is never lost.
- **Hybrid Retrieval (Dense + Thai BM25)**: Combines multilingual dense embeddings (`BAAI/bge-m3`) with Thai-tokenized lexical search (`PyThaiNLP` + `BM25Okapi`) via Reciprocal Rank Fusion (`rrf_k=60`).
- **Two-Stage Cross-Encoder Reranking**: Retrieves 15 candidates via Hybrid RRF (`fetch_k=15`), then scores each `[query, chunk]` pair using `BAAI/bge-reranker-v2-m3` to pass only the top 5 highest-precision chunks (`final_k=5`) to the LLM.
- **Guardrailed Thai System Prompt & Parsing**: Instructs the LLM to strictly cite provided context, select Option 9 when data is missing, and select Option 10 for out-of-scope questions. Includes a regex parser that removes `<think>...</think` reasoning blocks before extracting the choice number.
- **Resilient API Client**: Implements exponential backoff retries (`max_retries=5`) to recover from 429 Rate Limit and intermittent 502 Bad Gateway server errors during 100-question batch runs.
  
## Tech stack
| Component | Library/model | Role |
| --- | --- | --- |
| **Chunking** | `langchain-text-splitters` | Hierarchical text splitting |
| **Dense Embeddings** | `sentence-transformers` (`BAAI/bge-m3`) | 1024-dim normalized multilingual vector embeddings |
| **Thai Tokenization** | `pythainlp` | Word segmentation |
| **Sparse Retrieval** | `rank-bm25` (`BM25Okapi`) | Exact keyword, SKU, and model-name matching |
| **Reranking** | `sentence-transformers` (`BAAI/bge-reranker-v2-m3`) | Cross-encoder re-scoring of top-15 hybrid candidates |
| **LLM Generation** | ThaiLLM API(`kbtg`) | Grounded Thai Q&A generation (`temperature=0`) |
| **Runtime & Utilities** | Python 3.11, Google Colab, `numpy`, `requests` | Vector similarity, API handling, and CSV export |

## What I learned
- **Retrieval-Augmented Generation (RAG)**: Understanding how retrieval and generation work together to answer questions using external knowledge.
- **Dense Retrieval**: Using embedding models and vector similarity to retrieve semantically relevant information.
- **Sparse Retrieval**: Applying BM25 and keyword matching for information retrieval.
- **Hybrid Search**: Combining semantic and keyword-based retrieval to leverage the strengths of both approaches.
- **Reciprocal Rank Fusion**: Combining multiple ranked retrieval results into a unified ranking.
- **Cross-Encoder Reranking**: Using a reranker to evaluate and improve the relevance of retrieved documents.
- **Prompt Engineering**: Designing system prompts and structuring retrieved context to guide LLM responses.
- **LLM Experimentation**: Testing different LLMs and selecting a model based on observed task performance.
- **Model Evaluation**: Iteratively testing different pipeline configurations and comparing their results through Kaggle submissions.
- **API Integration**: Working with an external LLM API, handling request failures, rate limits, and retries.
