"""
RAG System - Retrieval module
"""
from typing import List, Dict, Optional
from .embed import Embedder, create_embedder
from .store import VectorStore, create_vector_store
from .chunks import chunk_directory
import os


class Retriever:
    """Main retrieval system that ties together embedding and storage"""

    def __init__(
        self,
        documents_dir: str = "data/documents",
        embedder: Optional[Embedder] = None,
        vector_store: Optional[VectorStore] = None,
        embedding_model: str = "all-MiniLM-L6-v2",
        db_path: str = "vector_store.db",
        top_k: int = 3
    ):
        """
        Initialize the retriever.

        Args:
            documents_dir: Directory containing markdown documents
            embedder: Optional embedder instance
            vector_store: Optional vector store instance
            embedding_model: Name of embedding model
            db_path: Path to vector store database
            top_k: Number of chunks to retrieve
        """
        self.documents_dir = documents_dir
        self.embedding_model = embedding_model
        self.top_k = top_k

        self.embedder = embedder or create_embedder(embedding_model)
        self.vector_store = vector_store or create_vector_store(db_path)

        self._indexed = False

    def index_documents(self, force: bool = False):
        """
        Index all documents in the documents directory.

        Args:
            force: Force re-indexing even if already indexed
        """
        if self._indexed and not force:
            print("Documents already indexed")
            return

        # Check if we already have vectors stored
        stats = self.vector_store.get_stats()
        if stats['total_vectors'] > 0 and not force:
            print(f"Found {stats['total_vectors']} existing vectors")
            self._indexed = True
            return

        print(f"Indexing documents from: {self.documents_dir}")

        # Get absolute path
        if not os.path.isabs(self.documents_dir):
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            docs_path = os.path.join(base_dir, self.documents_dir)
        else:
            docs_path = self.documents_dir

        # Chunk documents
        chunks = chunk_directory(docs_path)
        print(f"Created {len(chunks)} chunks from documents")

        # Generate embeddings
        texts = [chunk['text'] for chunk in chunks]
        embeddings = self.embedder.embed_texts(texts)

        # Store in vector DB
        self.vector_store.add_vectors(chunks, embeddings)

        self._indexed = True
        print("Indexing complete!")

    def retrieve(self, query: str) -> List[Dict]:
        """
        Retrieve relevant chunks for a query.

        Args:
            query: User query string

        Returns:
            List of relevant chunks with scores
        """
        if not self._indexed:
            self.index_documents()

        # Embed query
        query_embedding = self.embedder.embed_query(query)

        # Search vector store
        results = self.vector_store.search(query_embedding, top_k=self.top_k)

        return results

    def get_context(self, query: str) -> str:
        """
        Get formatted context from retrieved chunks.

        Args:
            query: User query

        Returns:
            Formatted context string
        """
        results = self.retrieve(query)

        if not results:
            return "No relevant context found."

        context_parts = []
        for i, result in enumerate(results, 1):
            context_parts.append(
                f"[Source {i}: {result['source']}]\n{result['text']}"
            )

        return "\n\n".join(context_parts)

    def get_sources(self, query: str) -> List[Dict]:
        """
        Get source information for retrieved chunks.

        Args:
            query: User query

        Returns:
            List of source info dicts
        """
        results = self.retrieve(query)
        return [
            {
                'source': r['source'],
                'score': r['score'],
                'preview': r['text'][:100] + "..." if len(r['text']) > 100 else r['text']
            }
            for r in results
        ]

    def get_stats(self) -> Dict:
        """Get statistics about the retriever"""
        return self.vector_store.get_stats()

    def close(self):
        """Close connections"""
        self.vector_store.close()


def create_retriever(
    documents_dir: str = "data/documents",
    top_k: int = 3
) -> Retriever:
    """
    Factory function to create a retriever.

    Args:
        documents_dir: Directory containing documents
        top_k: Number of chunks to retrieve

    Returns:
        Retriever instance
    """
    return Retriever(documents_dir=documents_dir, top_k=top_k)