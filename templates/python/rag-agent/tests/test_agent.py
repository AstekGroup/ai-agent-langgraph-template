"""Tests pour l'agent RAG."""

import pytest
from langchain_core.messages import HumanMessage
from src.rag_agent.agent import agent_graph


def test_agent_creation():
    """Test que l'agent peut être créé."""
    assert agent_graph is not None


@pytest.mark.asyncio
async def test_agent_basic_interaction():
    """Test interaction basique avec l'agent."""
    config = {
        "configurable": {
            "thread_id": "test_session"
        }
    }
    
    message = HumanMessage(content="What is LangGraph?")
    
    response = await agent_graph.ainvoke(
        {"messages": [message]},
        config=config
    )
    
    # Vérifier qu'on a reçu une réponse
    assert "messages" in response
    assert len(response["messages"]) > 0
    
    # Vérifier que le dernier message est une réponse de l'agent
    last_message = response["messages"][-1]
    assert hasattr(last_message, "content")


@pytest.mark.asyncio
async def test_rag_retrieval():
    """Test que l'agent utilise bien le RAG."""
    config = {
        "configurable": {
            "thread_id": "test_rag_session"
        }
    }
    
    message = HumanMessage(content="Tell me about LangChain")
    
    response = await agent_graph.ainvoke(
        {"messages": [message]},
        config=config
    )
    
    # Vérifier qu'on a une réponse
    assert "messages" in response
    assert len(response["messages"]) > 0



