"""
Retriever Agent - Searches vector database for relevant documentation chunks.
"""

import autogen
from typing import List, Dict
from config import OPENAI_MODEL, OPENAI_API_KEY, TEMPERATURE
from services.vector_store import search_chunks


def search_documentation(query: str) -> str:
    """
    Search function for the Retriever Agent to use.
    
    Args:
        query: Search query string
        
    Returns:
        Formatted string with retrieved chunks and their metadata, including similarity scores
    """
    results = search_chunks(query, top_k=5)
    
    if not results:
        return "No relevant chunks found in the documentation. The best match similarity is below the threshold."
    
    # Calculate similarity scores from distances (ChromaDB uses cosine distance)
    # Cosine distance: 0 = identical, 1 = orthogonal, 2 = opposite
    # Similarity: 1 - distance (higher is better)
    formatted_results = f"Found {len(results)} relevant chunks:\n\n"
    
    best_similarity = None
    
    for i, chunk in enumerate(results, 1):
        source_url = chunk["metadata"].get("source_url", "Unknown")
        distance = chunk.get("distance")
        
        if distance is not None:
            # Convert distance to similarity (1 - distance for cosine distance)
            similarity = 1 - distance
            if best_similarity is None:
                best_similarity = similarity
            
            formatted_results += f"Chunk {i} (similarity: {similarity:.2f}):\n"
            formatted_results += f"Source: {source_url}\n"
            formatted_results += f"Content: {chunk['content'][:500]}...\n\n"
        else:
            formatted_results += f"Chunk {i}:\n"
            formatted_results += f"Source: {source_url}\n"
            formatted_results += f"Content: {chunk['content'][:500]}...\n\n"
    
    # Add summary about relevance
    if best_similarity is not None:
        if best_similarity < 0.7:
            formatted_results += f"\n⚠️  Warning: Best match similarity ({best_similarity:.2f}) is below 0.7 threshold. Information may not be highly relevant."
        else:
            formatted_results += f"\n✓ Best match similarity: {best_similarity:.2f} (above 0.7 threshold - highly relevant)"
    
    return formatted_results


def create_retriever_agent() -> autogen.AssistantAgent:
    """
    Create and configure the Retriever Agent.
    
    Returns:
        Configured Retriever Agent instance
    """
    system_message = """You are a Retriever Agent with access to a vector database of React documentation.

Your job:
1. Search the vector database for chunks relevant to the user's question using the search_documentation function
2. Return the top 5 most relevant chunks with their similarity scores
3. Include source URLs for each chunk
4. If the best match has similarity < 0.7, clearly state that no highly relevant information was found

You have access to the search_documentation() function which takes a query and returns relevant documentation chunks with similarity scores.

Always be honest about what you found. If nothing relevant exists or similarity scores are low, say so clearly. The similarity score indicates how well the chunk matches the question (0.0 = no match, 1.0 = perfect match)."""

    return autogen.AssistantAgent(
        name="retriever_agent",
        system_message=system_message,
        llm_config={
            "model": OPENAI_MODEL,
            "api_key": OPENAI_API_KEY,
            "temperature": TEMPERATURE,
            "functions": [
                {
                    "name": "search_documentation",
                    "description": "Search the vector database for relevant documentation chunks",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "The search query to find relevant documentation"
                            }
                        },
                        "required": ["query"]
                    }
                }
            ],
            "function_call": {"name": "search_documentation"}
        },
        function_map={"search_documentation": search_documentation},
        human_input_mode="NEVER",
    )

