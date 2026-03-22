"""
RAG System - Text chunking module
"""
import re
from typing import List


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    """
    Split text into overlapping chunks.

    Args:
        text: Input text to chunk
        chunk_size: Maximum characters per chunk
        overlap: Number of overlapping characters between chunks

    Returns:
        List of text chunks
    """
    # Split into paragraphs first
    paragraphs = re.split(r'\n\s*\n', text)

    chunks = []
    current_chunk = ""

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        # If single paragraph exceeds chunk_size, split it
        if len(para) > chunk_size:
            if current_chunk:
                chunks.append(current_chunk.strip())
                current_chunk = ""

            # Split long paragraph by sentences
            sentences = re.split(r'(?<=[.!?])\s+', para)
            temp_chunk = ""
            for sentence in sentences:
                if len(temp_chunk) + len(sentence) + 1 > chunk_size:
                    if temp_chunk:
                        chunks.append(temp_chunk.strip())
                    temp_chunk = sentence
                else:
                    if temp_chunk:
                        temp_chunk += " " + sentence
                    else:
                        temp_chunk = sentence
            if temp_chunk:
                current_chunk = temp_chunk
        else:
            # Check if adding this paragraph would exceed chunk_size
            if len(current_chunk) + len(para) + 1 > chunk_size:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                # Start new chunk with overlap
                if current_chunk and overlap > 0:
                    current_chunk = current_chunk[-overlap:] + " " + para
                else:
                    current_chunk = para
            else:
                if current_chunk:
                    current_chunk += "\n\n" + para
                else:
                    current_chunk = para

    if current_chunk:
        chunks.append(current_chunk.strip())

    return chunks


def chunk_markdown_file(file_path: str, chunk_size: int = 500) -> List[dict]:
    """
    Read a markdown file and return chunks with metadata.

    Args:
        file_path: Path to markdown file
        chunk_size: Maximum characters per chunk

    Returns:
        List of dicts with 'text', 'source', 'chunk_id' keys
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()

    chunks = chunk_text(content, chunk_size)
    source = file_path.split('/')[-1]

    return [
        {
            "text": chunk,
            "source": source,
            "chunk_id": idx
        }
        for idx, chunk in enumerate(chunks)
    ]


def chunk_directory(directory: str, chunk_size: int = 500) -> List[dict]:
    """
    Chunk all markdown files in a directory.

    Args:
        directory: Path to directory containing .md files
        chunk_size: Maximum characters per chunk

    Returns:
        List of all chunks with metadata
    """
    import os

    all_chunks = []
    md_files = sorted([f for f in os.listdir(directory) if f.endswith('.md')])

    for filename in md_files:
        file_path = os.path.join(directory, filename)
        file_chunks = chunk_markdown_file(file_path, chunk_size)
        all_chunks.extend(file_chunks)

    return all_chunks