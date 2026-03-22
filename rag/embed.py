"""
RAG System - Embedding generation module
"""
from sentence_transformers import SentenceTransformer
import numpy as np
from typing import List


class Embedder:
    """Generate embeddings for text using sentence-transformers"""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize the embedder.

        Args:
            model_name: Name of the sentence-transformers model
        """
        self.model_name = model_name
        self.model = None
        self.dimension = None

    def load_model(self):
        """Load the sentence-transformers model"""
        if self.model is None:
            print(f"Loading embedding model: {self.model_name}")
            self.model = SentenceTransformer(self.model_name)
            self.dimension = self.model.get_sentence_embedding_dimension()
            print(f"Model loaded. Embedding dimension: {self.dimension}")
        return self.model

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """
        Generate embeddings for a list of texts.

        Args:
            texts: List of text strings

        Returns:
            Numpy array of embeddings, shape (n_texts, embedding_dim)
        """
        if self.model is None:
            self.load_model()

        embeddings = self.model.encode(texts, show_progress_bar=False)
        return embeddings

    def embed_query(self, query: str) -> np.ndarray:
        """
        Generate embedding for a single query.

        Args:
            query: Query string

        Returns:
            Numpy array of embedding
        """
        return self.embed_texts([query])[0]


def create_embedder(model_name: str = "all-MiniLM-L6-v2") -> Embedder:
    """
    Factory function to create an embedder.

    Args:
        model_name: Name of the sentence-transformers model

    Returns:
        Embedder instance
    """
    return Embedder(model_name)