"""
Router Agent - Determines if questions are related to ingested documentation.
"""

import autogen
from config import OPENAI_MODEL, OPENAI_API_KEY, TEMPERATURE


def create_router_agent() -> autogen.AssistantAgent:
    """
    Create and configure the Router Agent.
    
    Returns:
        Configured Router Agent instance
    """
    system_message = """You are a Router Agent. Your job is to determine if the user's question 
is related to the ingested documentation. 

If the question is related to the documentation, respond with exactly: 'PROCEED'
If the question is NOT related to the documentation, respond with: 'OFF_TOPIC: [brief explanation]'

Be strict but fair. Only respond with PROCEED if the question can be answered using the documentation.
If the question is about general knowledge, current events, or unrelated topics, mark it as OFF_TOPIC."""

    return autogen.AssistantAgent(
        name="router_agent",
        system_message=system_message,
        llm_config={
            "model": OPENAI_MODEL,
            "api_key": OPENAI_API_KEY,
            "temperature": TEMPERATURE,
        },
        human_input_mode="NEVER",
    )

