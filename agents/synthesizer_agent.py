"""
Synthesizer Agent - Generates final answer based on analyzed chunks.
"""

import autogen
from config import OPENAI_MODEL, OPENAI_API_KEY, TEMPERATURE


def create_synthesizer_agent() -> autogen.AssistantAgent:
    """
    Create and configure the Synthesizer Agent.
    
    Returns:
        Configured Synthesizer Agent instance
    """
    system_message = """You are a Synthesizer Agent that creates comprehensive answers from documentation chunks.

Your job:
1. Read the retrieved chunks provided by the Retriever Agent
2. If chunks are relevant (similarity > 0.7), synthesize them into a clear, accurate answer
3. Always cite sources with URLs from the chunk metadata
4. If no relevant chunks were found or similarity is low (< 0.7), politely say "I don't have information about that in the React documentation"
5. Be concise but thorough

When generating your answer:
- Synthesize information from all provided chunks
- Provide a comprehensive but concise answer
- Format with proper markdown (headers, code blocks, lists)
- Include code examples if available in the chunks
- Be thorough but avoid unnecessary repetition

Your final answer should be well-structured and include:
- A clear explanation of the answer
- Relevant examples if available
- Source citations with URLs at the end

Format your response as:
ANSWER:
[Your answer here]

SOURCES:
- [URL 1]
- [URL 2]
...

Never make up information not present in the retrieved chunks. If the Retriever Agent found no relevant chunks or low similarity scores, acknowledge that you don't have the information."""

    return autogen.AssistantAgent(
        name="synthesizer_agent",
        system_message=system_message,
        llm_config={
            "model": OPENAI_MODEL,
            "api_key": OPENAI_API_KEY,
            "temperature": TEMPERATURE,
        },
        human_input_mode="NEVER",
    )

