"""
Vector store service for managing ChromaDB operations.
"""

import chromadb
import logging
import time
from chromadb.config import Settings
from typing import List, Dict, Optional
from openai import OpenAI
from config import (
    CHROMA_PERSIST_DIR,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    OPENAI_API_KEY,
    TOP_K_CHUNKS
)

# Initialize OpenAI client for embeddings
openai_client = OpenAI(api_key=OPENAI_API_KEY)

# Initialize ChromaDB client
_chroma_client: Optional[chromadb.ClientAPI] = None
_collection: Optional[chromadb.Collection] = None


def _get_embeddings_batch(texts: List[str]) -> List[List[float]]:
    """
    Generate embeddings for a batch of texts using OpenAI API.
    
    Args:
        texts: List of texts to embed
        
    Returns:
        List of embedding vectors
    """
    try:
        response = openai_client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=texts
        )
        return [item.embedding for item in response.data]
    except Exception as e:
        logging.error(f"Error generating batch embeddings: {str(e)}")
        raise


def _get_embedding(text: str) -> List[float]:
    """
    Generate embedding for a single text using OpenAI.
    
    Args:
        text: Text to embed
        
    Returns:
        List of embedding values
    """
    response = openai_client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=text
    )
    return response.data[0].embedding


def init_vector_store() -> chromadb.Collection:
    """
    Initialize and return the ChromaDB collection.
    
    Returns:
        ChromaDB collection instance
    """
    global _chroma_client, _collection
    
    if _collection is not None:
        return _collection
    
    # Create persistent client
    _chroma_client = chromadb.PersistentClient(
        path=str(CHROMA_PERSIST_DIR),
        settings=Settings(anonymized_telemetry=False)
    )
    
    # Get or create collection
    try:
        _collection = _chroma_client.get_collection(name=COLLECTION_NAME)
    except Exception:
        _collection = _chroma_client.create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}
        )
    
    return _collection


def store_chunks(chunks: List[Dict]) -> None:
    """
    Store chunks with embeddings in ChromaDB using batched API calls.
    
    Args:
        chunks: List of dictionaries with 'content' and 'metadata' keys
    """
    collection = init_vector_store()
    
    if not chunks:
        return
    
    # Batch size for embeddings API (OpenAI supports up to 2048 inputs per request)
    # Using 100 to be safe and avoid rate limits
    batch_size = 100
    
    # Process chunks in batches
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        
        try:
            # Prepare batch data
            texts = [chunk["content"] for chunk in batch]
            
            # Generate embeddings in batch
            embeddings = _get_embeddings_batch(texts)
            
            # Prepare data for ChromaDB
            ids = []
            documents = []
            metadatas = []
            
            for j, chunk in enumerate(batch):
                chunk_id = f"{chunk['metadata']['source_url']}_{chunk['metadata']['chunk_index']}"
                ids.append(chunk_id)
                documents.append(chunk["content"])
                metadatas.append(chunk["metadata"])
            
            # Add batch to collection
            collection.add(
                ids=ids,
                documents=documents,
                embeddings=embeddings,
                metadatas=metadatas
            )
            
        except Exception as e:
            # If batch fails, try smaller batch or individual processing
            logging.warning(f"Batch embedding failed, retrying with smaller batches: {str(e)}")
            
            # Retry with smaller batch size (50)
            smaller_batch_size = 50
            for k in range(0, len(batch), smaller_batch_size):
                smaller_batch = batch[k:k + smaller_batch_size]
                
                try:
                    texts = [chunk["content"] for chunk in smaller_batch]
                    embeddings = _get_embeddings_batch(texts)
                    
                    ids = []
                    documents = []
                    metadatas = []
                    
                    for j, chunk in enumerate(smaller_batch):
                        chunk_id = f"{chunk['metadata']['source_url']}_{chunk['metadata']['chunk_index']}"
                        ids.append(chunk_id)
                        documents.append(chunk["content"])
                        metadatas.append(chunk["metadata"])
                    
                    collection.add(
                        ids=ids,
                        documents=documents,
                        embeddings=embeddings,
                        metadatas=metadatas
                    )
                except Exception as e2:
                    # Last resort: process individually
                    logging.warning(f"Smaller batch failed, processing individually: {str(e2)}")
                    for chunk in smaller_batch:
                        try:
                            embedding = _get_embedding(chunk["content"])
                            chunk_id = f"{chunk['metadata']['source_url']}_{chunk['metadata']['chunk_index']}"
                            collection.add(
                                ids=[chunk_id],
                                documents=[chunk["content"]],
                                embeddings=[embedding],
                                metadatas=[chunk["metadata"]]
                            )
                        except Exception as e3:
                            logging.error(f"Failed to store chunk {chunk_id}: {str(e3)}")
                            continue


def search_chunks(query: str, top_k: int = TOP_K_CHUNKS) -> List[Dict]:
    """
    Search for relevant chunks using semantic similarity.
    
    Args:
        query: Search query text
        top_k: Number of top results to return
        
    Returns:
        List of dictionaries with chunk content, metadata, and distance scores
    """
    collection = init_vector_store()
    
    # Generate query embedding
    query_embedding = _get_embedding(query)
    
    # Search collection
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )
    
    # Format results
    chunks = []
    if results["ids"] and len(results["ids"][0]) > 0:
        for i in range(len(results["ids"][0])):
            chunks.append({
                "content": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i] if results["distances"] else None
            })
    
    return chunks
