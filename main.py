"""
Main RAG Workflow
Orchestrates the entire RAG pipeline.
"""

from dotenv import load_dotenv

from src.bootstrap import ensure_nltk_resources
from src.input_guardrails import InputGuardrails
from src.query_processing import QueryProcessor
from src.semantic_cache import SemanticCache
from src.hybrid_retrieval import HybridRetriever
from src.reranker import Reranker
from src.prompt_builder import PromptBuilder
from src.llm import LLMHandler
from src.output_guardrails import OutputGuardrails
from src.response import ResponseHandler

load_dotenv()

class RAGWorkflow:
    def __init__(self, documents: list[str]):
        self.input_guardrails = InputGuardrails()
        self.query_processor = QueryProcessor()
        self.semantic_cache = SemanticCache()
        self.hybrid_retriever = HybridRetriever(documents)
        self.reranker = Reranker()
        self.prompt_builder = PromptBuilder()
        self.llm = LLMHandler()
        self.output_guardrails = OutputGuardrails()
        self.response_handler = ResponseHandler()

    def process_query(self, query: str) -> dict:
        # 1. Input Guardrails
        valid, processed_query = self.input_guardrails.validate(query)
        if not valid:
            return {"error": processed_query}

        # 2. Query Processing
        processed_query = self.query_processor.process(processed_query)

        # 3. Semantic Cache
        cached_response = self.semantic_cache.check_cache(processed_query)
        if cached_response:
            return cached_response

        # 4. Hybrid Retrieval
        retrieved_docs = self.hybrid_retriever.retrieve(processed_query, k=10)

        # 5. Reranker
        reranked_docs = self.reranker.rerank(processed_query, retrieved_docs, top_k=3)

        # 6. Prompt Builder
        prompt = self.prompt_builder.build_prompt(processed_query, reranked_docs)

        # 7. LLM
        raw_response = self.llm.generate(prompt)

        # 8. Output Guardrails
        valid, filtered_response = self.output_guardrails.validate(raw_response)
        if not valid:
            return {"error": filtered_response}

        # 9. Response
        final_response = self.response_handler.format_response(filtered_response, reranked_docs)

        # Cache the response
        self.semantic_cache.add_to_cache(processed_query, final_response)

        return final_response

if __name__ == "__main__":
    ensure_nltk_resources(download_missing=True)

    # Sample documents
    docs = [
        "The capital of France is Paris.",
        "Python is a programming language.",
        "Machine learning is a subset of AI.",
        "The Eiffel Tower is in Paris.",
        "OpenAI developed GPT models.",
    ]

    rag = RAGWorkflow(docs)

    while True:
        query = input("Enter your query (or 'quit' to exit): ")
        if query.lower() == 'quit':
            break
        result = rag.process_query(query)
        if "error" in result:
            print(f"Error: {result['error']}")
            continue

        answer = result.get('answer')
        if not answer:
            print("No answer found in result; this may be a guardrail block or internal issue.")
            continue

        print(f"Answer: {answer}")
        if "sources" in result:
            print("Sources:")
            for source in result["sources"]:
                print(f"- {source}")
