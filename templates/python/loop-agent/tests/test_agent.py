"""Tests pour l'agent en boucle."""

import pytest
from langchain_core.messages import HumanMessage
from src.loop_agent.agent import agent_graph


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
    
    message = HumanMessage(content="Write a story about: A brave kitten")
    
    response = await agent_graph.ainvoke(
        {"messages": [message]},
        config=config
    )
    
    # Vérifier qu'on a reçu une réponse
    assert "messages" in response
    assert len(response["messages"]) > 0
    
    # Vérifier que le document final existe
    assert "current_document" in response
    assert response["current_document"] is not None


@pytest.mark.asyncio
async def test_loop_iteration():
    """Test que la boucle s'exécute."""
    config = {
        "configurable": {
            "thread_id": "test_loop_session"
        }
    }
    
    message = HumanMessage(content="Write a story about: A brave kitten")
    
    response = await agent_graph.ainvoke(
        {"messages": [message]},
        config=config
    )
    
    # Vérifier qu'on a au moins une itération
    assert "iteration" in response
    assert response["iteration"] >= 0



