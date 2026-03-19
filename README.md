# Production RAG System

This repository contains a modular Retrieval-Augmented Generation (RAG) pipeline with:

- input guardrails
- query preprocessing
- semantic caching
- hybrid retrieval (dense + sparse)
- reranking
- prompt construction
- Ollama-based LLM generation
- output guardrails
- response formatting

## Runtime

- Python 3.11+
- Local Ollama server
- An Ollama model available locally, defaulting to `qwen3:4b`

You can override the default model with `OLLAMA_MODEL` in your environment or `.env` file.

## Installation

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Make sure Ollama is installed and running.
4. Pull the model you want to use if it is not already available locally:

```bash
ollama pull qwen3:4b
```

5. Optional: create a `.env` file with:

```env
OLLAMA_MODEL=qwen3:4b
```

## Notes on Setup

- `main.py` explicitly bootstraps required NLTK resources before creating the workflow.
- The retriever and reranker use `sentence-transformers` models. If those models are not already cached locally, the first run may download them.
- Semantic cache files are written to the project root as `semantic_cache.index` and `semantic_cache_meta.pkl`.

## Usage

Run the application:

```bash
python main.py
```

Enter queries interactively. Type `quit` to exit.

## Tests

Run the current unit tests with:

```bash
python -m unittest tests.test_guardrails
```

## Project Structure

- `main.py`: workflow orchestration and CLI entrypoint
- `src/bootstrap.py`: explicit setup for local NLP resources
- `src/hybrid_retrieval.py`: dense + sparse hybrid retrieval
- `src/llm.py`: Ollama client integration
- `tests/test_guardrails.py`: focused guardrail tests

## Configuration

Most tuning knobs currently live in each module's constructor, including:

- retrieval weights and BM25 parameters
- reranker model selection
- LLM model name and temperature
- guardrail limits
