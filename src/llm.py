"""
LLM Module
Handles interaction with the Ollama Qwen3:4b model via Ollama local client.
"""

import os
from ollama import Client

class LLMHandler:
    def __init__(self, model_name: str = "qwen3:4b", temperature: float = 0.7):
        self.model_name = os.getenv("OLLAMA_MODEL", model_name)
        self.temperature = temperature
        self.client = Client()

    def generate(self, prompt: str) -> str:
        """
        Generate response from Ollama model.
        """
        # Ollama API uses `template` and `system` for context; here we keep it simple with prompt in `prompt`.
        response = self.client.generate(
            model=self.model_name,
            prompt=prompt,
            options={"temperature": self.temperature},
            stream=False,
        )

        # Ollama's GenerateResponse exposes the generated text as `response`.
        if hasattr(response, 'response'):
            return response.response
        if isinstance(response, dict) and 'response' in response:
            return response['response']
        return str(response)
