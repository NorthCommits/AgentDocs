"""
Text chunking service for splitting documentation into manageable pieces.
"""

import tiktoken
from datetime import datetime
from typing import List, Dict
from config import MAX_CHUNK_SIZE, CHUNK_OVERLAP, MIN_CHUNK_SIZE


def count_tokens(text: str) -> int:
    """
    Count tokens in text using tiktoken.
    
    Args:
        text: Text to count tokens for
        
    Returns:
        Number of tokens
    """
    encoding = tiktoken.encoding_for_model("gpt-3.5-turbo")
    return len(encoding.encode(text))


def chunk_text(text: str, url: str, max_tokens: int = MAX_CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[Dict]:
    """
    Split text into chunks of approximately max_tokens tokens.
    Uses recursive splitting strategy: paragraphs -> lines -> sentences -> words.
    
    Args:
        text: The text to chunk
        url: Source URL for metadata
        max_tokens: Maximum chunk size in tokens (default: 800)
        overlap: Overlap between chunks in tokens (default: 100)
        
    Returns:
        List of dictionaries containing chunk content and metadata
    """
    encoding = tiktoken.encoding_for_model("gpt-3.5-turbo")
    chunks = []
    chunk_index = 0
    
    # Strategy 1: Split by paragraphs (double newline)
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    
    current_chunk_parts = []
    current_tokens = 0
    
    for paragraph in paragraphs:
        paragraph_tokens = count_tokens(paragraph)
        
        # If paragraph itself is too large, split it further
        if paragraph_tokens > max_tokens:
            # Split paragraph into sentences
            sentences = _split_into_sentences(paragraph)
            
            for sentence in sentences:
                sentence_tokens = count_tokens(sentence)
                
                # If sentence is too large, split by words (last resort)
                if sentence_tokens > max_tokens:
                    words = sentence.split()
                    current_word_chunk = []
                    current_word_tokens = 0
                    
                    for word in words:
                        word_tokens = count_tokens(word + " ")
                        
                        if current_word_tokens + word_tokens > max_tokens and current_word_chunk:
                            # Finalize word chunk
                            word_chunk_text = " ".join(current_word_chunk)
                            chunks.append(_create_chunk_dict(word_chunk_text, url, chunk_index))
                            chunk_index += 1
                            
                            # Start new chunk with overlap
                            current_word_chunk = _get_overlap_words(current_word_chunk, overlap, encoding)
                            current_word_tokens = count_tokens(" ".join(current_word_chunk))
                        
                        current_word_chunk.append(word)
                        current_word_tokens += word_tokens
                    
                    # Add remaining words to current chunk parts
                    if current_word_chunk:
                        remaining_text = " ".join(current_word_chunk)
                        remaining_tokens = count_tokens(remaining_text)
                        
                        if current_tokens + remaining_tokens > max_tokens and current_chunk_parts:
                            # Finalize current chunk
                            chunk_text_content = "\n\n".join(current_chunk_parts)
                            chunks.append(_create_chunk_dict(chunk_text_content, url, chunk_index))
                            chunk_index += 1
                            
                            # Start new chunk with overlap
                            current_chunk_parts = _get_overlap_parts(current_chunk_parts, overlap, encoding)
                            current_tokens = count_tokens("\n\n".join(current_chunk_parts))
                        
                        current_chunk_parts.append(remaining_text)
                        current_tokens += remaining_tokens
                else:
                    # Sentence fits, add to current chunk
                    if current_tokens + sentence_tokens > max_tokens and current_chunk_parts:
                        # Finalize current chunk
                        chunk_text_content = "\n\n".join(current_chunk_parts)
                        chunks.append(_create_chunk_dict(chunk_text_content, url, chunk_index))
                        chunk_index += 1
                        
                        # Start new chunk with overlap
                        current_chunk_parts = _get_overlap_parts(current_chunk_parts, overlap, encoding)
                        current_tokens = count_tokens("\n\n".join(current_chunk_parts))
                    
                    current_chunk_parts.append(sentence)
                    current_tokens += sentence_tokens
        else:
            # Paragraph fits, add to current chunk
            if current_tokens + paragraph_tokens > max_tokens and current_chunk_parts:
                # Finalize current chunk
                chunk_text_content = "\n\n".join(current_chunk_parts)
                chunks.append(_create_chunk_dict(chunk_text_content, url, chunk_index))
                chunk_index += 1
                
                # Start new chunk with overlap
                current_chunk_parts = _get_overlap_parts(current_chunk_parts, overlap, encoding)
                current_tokens = count_tokens("\n\n".join(current_chunk_parts))
            
            current_chunk_parts.append(paragraph)
            current_tokens += paragraph_tokens
    
    # Add remaining content as final chunk
    if current_chunk_parts:
        chunk_text_content = "\n\n".join(current_chunk_parts)
        final_tokens = count_tokens(chunk_text_content)
        
        # Only add if it meets minimum size requirement
        if final_tokens >= MIN_CHUNK_SIZE:
            chunks.append(_create_chunk_dict(chunk_text_content, url, chunk_index))
    
    # Validate all chunks are within token limits
    validated_chunks = []
    for chunk in chunks:
        chunk_tokens = count_tokens(chunk["content"])
        if chunk_tokens > 8191:  # Hard limit for embeddings
            # Force split this chunk
            split_chunks = _force_split_large_chunk(chunk["content"], url, chunk["metadata"]["chunk_index"], encoding)
            validated_chunks.extend(split_chunks)
        elif chunk_tokens >= MIN_CHUNK_SIZE:
            validated_chunks.append(chunk)
    
    return validated_chunks


def _split_into_sentences(text: str) -> List[str]:
    """
    Split text into sentences.
    
    Args:
        text: Text to split
        
    Returns:
        List of sentences
    """
    # Simple sentence splitting on period, exclamation, question mark
    import re
    sentences = re.split(r'(?<=[.!?])\s+', text)
    return [s.strip() for s in sentences if s.strip()]


def _get_overlap_parts(parts: List[str], overlap_tokens: int, encoding: tiktoken.Encoding) -> List[str]:
    """
    Get overlap parts from the end of the current chunk.
    
    Args:
        parts: List of text parts
        overlap_tokens: Target overlap in tokens
        encoding: Tokenizer encoding
        
    Returns:
        List of parts for overlap
    """
    if not parts:
        return []
    
    # Start from the last part and work backwards
    overlap_parts = []
    current_tokens = 0
    
    for part in reversed(parts):
        part_tokens = len(encoding.encode(part))
        if current_tokens + part_tokens <= overlap_tokens * 1.5:  # Allow some flexibility
            overlap_parts.insert(0, part)
            current_tokens += part_tokens
        else:
            # If the last part is too large, take a portion of it
            if not overlap_parts:
                # Take last part anyway (better than nothing)
                overlap_parts.insert(0, part)
            break
    
    return overlap_parts if overlap_parts else parts[-1:] if parts else []


def _get_overlap_words(words: List[str], overlap_tokens: int, encoding: tiktoken.Encoding) -> List[str]:
    """
    Get overlap words from the end of the current chunk.
    
    Args:
        words: List of words
        overlap_tokens: Target overlap in tokens
        encoding: Tokenizer encoding
        
    Returns:
        List of words for overlap
    """
    if not words:
        return []
    
    overlap_words = []
    current_tokens = 0
    
    for word in reversed(words):
        word_tokens = len(encoding.encode(word + " "))
        if current_tokens + word_tokens <= overlap_tokens * 1.5:
            overlap_words.insert(0, word)
            current_tokens += word_tokens
        else:
            break
    
    return overlap_words if overlap_words else words[-10:] if len(words) >= 10 else words


def _create_chunk_dict(content: str, url: str, chunk_index: int) -> Dict:
    """
    Create a chunk dictionary with metadata.
    
    Args:
        content: Chunk content
        url: Source URL
        chunk_index: Chunk index
        
    Returns:
        Dictionary with content and metadata
    """
    return {
        "content": content,
        "metadata": {
            "source_url": url,
            "chunk_index": chunk_index,
            "timestamp": datetime.now().isoformat()
        }
    }


def _force_split_large_chunk(content: str, url: str, base_index: int, encoding: tiktoken.Encoding) -> List[Dict]:
    """
    Force split a chunk that exceeds token limits.
    
    Args:
        content: Content to split
        url: Source URL
        base_index: Base chunk index
        encoding: Tokenizer encoding
        
    Returns:
        List of split chunks
    """
    chunks = []
    words = content.split()
    current_chunk_words = []
    current_tokens = 0
    chunk_index = 0
    
    for word in words:
        word_with_space = word + " "
        word_tokens = len(encoding.encode(word_with_space))
        
        if current_tokens + word_tokens > 8000:  # Safe limit
            if current_chunk_words:
                chunk_text = " ".join(current_chunk_words)
                chunks.append(_create_chunk_dict(chunk_text, url, base_index + chunk_index))
                chunk_index += 1
                current_chunk_words = []
                current_tokens = 0
        
        current_chunk_words.append(word)
        current_tokens += word_tokens
    
    # Add remaining words
    if current_chunk_words:
        chunk_text = " ".join(current_chunk_words)
        chunks.append(_create_chunk_dict(chunk_text, url, base_index + chunk_index))
    
    return chunks
