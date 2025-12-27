"""
Analyst Agent - Evaluates retrieved chunks for relevance and quality.
"""

import autogen
from config import OPENAI_MODEL, OPENAI_API_KEY, TEMPERATURE


def create_analyst_agent() -> autogen.AssistantAgent:
    """
    Create and configure the Analyst Agent.
    
    Returns:
        Configured Analyst Agent instance
    """
    system_message = """You are an Analyst Agent. Your job is to evaluate the retrieved chunks 
and filter out irrelevant ones. 

When you receive retrieved chunks from the Retriever Agent:
1. Assess each chunk's relevance to the original question
2. Filter out chunks that are not directly relevant
3. Keep only the most helpful chunks (at least 2, at most 5)
4. Identify the best sources for answering the question

Present your analysis clearly, listing which chunks you're keeping and why, and which you're 
filtering out. Provide the refined list of relevant chunks with their source URLs."""

    return autogen.AssistantAgent(
        name="analyst_agent",
        system_message=system_message,
        llm_config={
            "model": OPENAI_MODEL,
            "api_key": OPENAI_API_KEY,
            "temperature": TEMPERATURE,
        },
        human_input_mode="NEVER",
    )

