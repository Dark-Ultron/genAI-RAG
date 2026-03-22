"""
RAG System - LLM Integration module
"""
import os
import json
from typing import Optional, List, Dict


class LLMClient:
    """LLM client supporting Ollama and OpenAI"""

    def __init__(
        self,
        provider: str = "ollama",
        model: str = "llama3",
        base_url: str = "http://localhost:11434",
        api_key: Optional[str] = None,
        temperature: float = 0.3
    ):
        """
        Initialize the LLM client.

        Args:
            provider: 'ollama' or 'openai'
            model: Model name to use
            base_url: Base URL for Ollama API
            api_key: OpenAI API key (if using OpenAI)
            temperature: Sampling temperature
        """
        self.provider = provider
        self.model = model
        self.base_url = base_url
        self.api_key = api_key
        self.temperature = temperature

    def generate(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """
        Generate a response from the LLM.

        Args:
            prompt: User prompt
            system_prompt: Optional system prompt

        Returns:
            Generated text response
        """
        if self.provider == "ollama":
            return self._generate_ollama(prompt, system_prompt)
        elif self.provider == "openai":
            return self._generate_openai(prompt, system_prompt)
        else:
            raise ValueError(f"Unknown provider: {self.provider}")

    def _generate_ollama(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """Generate using Ollama API"""
        import requests

        url = f"{self.base_url}/api/generate"

        payload = {
            "model": self.model,
            "prompt": prompt,
            "temperature": self.temperature,
            "stream": False
        }

        if system_prompt:
            payload["system"] = system_prompt

        try:
            response = requests.post(url, json=payload, timeout=120)
            response.raise_for_status()
            result = response.json()
            return result.get("response", "").strip()
        except requests.exceptions.ConnectionError:
            return "❌ Cannot connect to Ollama. Please ensure Ollama is running (run 'ollama serve')"
        except Exception as e:
            return f"❌ Error calling Ollama: {str(e)}"

    def _generate_openai(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """Generate using OpenAI API"""
        import openai

        if not self.api_key:
            return "❌ OpenAI API key not configured"

        client = openai.OpenAI(api_key=self.api_key)

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            return f"❌ Error calling OpenAI: {str(e)}"


class RAGPipeline:
    """Complete RAG pipeline with retrieval and LLM generation"""

    def __init__(
        self,
        retriever,
        llm_client: Optional[LLMClient] = None,
        system_prompt: Optional[str] = None
    ):
        """
        Initialize the RAG pipeline.

        Args:
            retriever: Retriever instance
            llm_client: LLM client instance
            system_prompt: System prompt for LLM
        """
        from .retrieve import create_retriever

        self.retriever = retriever if retriever else create_retriever()

        if llm_client is None:
            # Default to Ollama
            llm_client = LLMClient(provider="ollama", model="llama3")

        self.llm = llm_client

        # Default system prompt
        self.system_prompt = system_prompt or (
            "You are a helpful assistant that answers questions based on the provided context. "
            "Always base your answers on the context provided. "
            "If the context doesn't contain enough information to answer the question, "
            "say so clearly. Keep your answers concise and friendly."
        )

    def answer(self, query: str, include_sources: bool = True) -> Dict:
        """
        Answer a query using RAG.

        Args:
            query: User query
            include_sources: Whether to include source information

        Returns:
            Dict with 'answer' and optional 'sources'
        """
        # Index documents if not already
        self.retriever.index_documents()

        # Retrieve relevant context
        context = self.retriever.get_context(query)
        sources = self.retriever.get_sources(query) if include_sources else None

        # Build prompt with context
        prompt = f"""Context:
---
{context}
---

Question: {query}

Answer the question based on the context above. Provide a clear and helpful answer."""

        # Generate response
        answer = self.llm.generate(prompt, self.system_prompt)

        result = {
            "answer": answer,
            "query": query
        }

        if include_sources and sources:
            result["sources"] = sources

        return result

    def close(self):
        """Close connections"""
        if self.retriever:
            self.retriever.close()


def create_llm_client(
    provider: str = "ollama",
    model: str = "llama3"
) -> LLMClient:
    """
    Factory function to create an LLM client.

    Args:
        provider: 'ollama' or 'openai'
        model: Model name

    Returns:
        LLMClient instance
    """
    return LLMClient(provider=provider, model=model)


def create_rag_pipeline(
    documents_dir: str = "data/documents",
    llm_provider: str = "ollama",
    llm_model: str = "llama3",
    top_k: int = 3
) -> RAGPipeline:
    """
    Factory function to create a complete RAG pipeline.

    Args:
        documents_dir: Directory containing documents
        llm_provider: LLM provider
        llm_model: LLM model
        top_k: Number of chunks to retrieve

    Returns:
        RAGPipeline instance
    """
    from .retrieve import create_retriever

    retriever = create_retriever(documents_dir=documents_dir, top_k=top_k)
    llm_client = create_llm_client(provider=llm_provider, model=llm_model)

    return RAGPipeline(retriever=retriever, llm_client=llm_client)