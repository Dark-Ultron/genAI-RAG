"""
RAG System - Vector storage module using SQLite
"""
import sqlite3
import json
import numpy as np
from typing import List, Dict, Tuple
import os


class VectorStore:
    """Simple vector store using SQLite"""

    def __init__(self, db_path: str = "vector_store.db"):
        """
        Initialize the vector store.

        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = db_path
        self.conn = None
        self._init_db()

    def _init_db(self):
        """Initialize the database schema"""
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row

        cursor = self.conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS vectors (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chunk_id TEXT NOT NULL,
                source TEXT NOT NULL,
                text TEXT NOT NULL,
                embedding BLOB NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Create index for faster similarity search
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_source ON vectors(source)
        """)

        self.conn.commit()

    def add_vectors(self, chunks: List[Dict], embeddings: np.ndarray):
        """
        Add chunks and their embeddings to the store.

        Args:
            chunks: List of dicts with 'text', 'source', 'chunk_id'
            embeddings: Numpy array of embeddings
        """
        cursor = self.conn.cursor()

        for chunk, embedding in zip(chunks, embeddings):
            # Convert numpy array to bytes
            embedding_bytes = embedding.tobytes()

            cursor.execute("""
                INSERT INTO vectors (chunk_id, source, text, embedding)
                VALUES (?, ?, ?, ?)
            """, (chunk['chunk_id'], chunk['source'], chunk['text'], embedding_bytes))

        self.conn.commit()
        print(f"Added {len(chunks)} vectors to store")

    def search(self, query_embedding: np.ndarray, top_k: int = 3) -> List[Dict]:
        """
        Search for similar vectors using cosine similarity.

        Args:
            query_embedding: Query embedding vector
            top_k: Number of results to return

        Returns:
            List of dicts with 'text', 'source', 'chunk_id', 'score'
        """
        cursor = self.conn.cursor()

        # Get all embeddings
        cursor.execute("SELECT id, chunk_id, source, text, embedding FROM vectors")
        rows = cursor.fetchall()

        if not rows:
            return []

        # Calculate cosine similarity
        results = []
        for row in rows:
            stored_embedding = np.frombuffer(row['embedding'], dtype=np.float32)

            # Cosine similarity = dot(a, b) / (||a|| * ||b||)
            norm_query = np.linalg.norm(query_embedding)
            norm_stored = np.linalg.norm(stored_embedding)

            if norm_query == 0 or norm_stored == 0:
                similarity = 0
            else:
                similarity = np.dot(query_embedding, stored_embedding) / (norm_query * norm_stored)

            results.append({
                'id': row['id'],
                'chunk_id': row['chunk_id'],
                'source': row['source'],
                'text': row['text'],
                'score': float(similarity)
            })

        # Sort by score and get top_k
        results.sort(key=lambda x: x['score'], reverse=True)
        return results[:top_k]

    def get_stats(self) -> Dict:
        """Get statistics about the vector store"""
        cursor = self.conn.cursor()
        cursor.execute("SELECT COUNT(*) as count FROM vectors")
        count = cursor.fetchone()['count']

        cursor.execute("SELECT DISTINCT source FROM vectors")
        sources = [row['source'] for row in cursor.fetchall()]

        return {
            'total_vectors': count,
            'sources': sources
        }

    def clear(self):
        """Clear all vectors from the store"""
        cursor = self.conn.cursor()
        cursor.execute("DELETE FROM vectors")
        self.conn.commit()
        print("Vector store cleared")

    def close(self):
        """Close the database connection"""
        if self.conn:
            self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


def create_vector_store(db_path: str = "vector_store.db") -> VectorStore:
    """
    Factory function to create a vector store.

    Args:
        db_path: Path to SQLite database file

    Returns:
        VectorStore instance
    """
    return VectorStore(db_path)