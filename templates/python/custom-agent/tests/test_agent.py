"""Tests pour l'agent personnalisé."""

import pytest
from langchain_core.messages import HumanMessage
from src.custom_agent.agent import agent_graph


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
    
    # Vérifier que l'histoire finale existe
    assert "current_story" in response
    assert response["current_story"] is not None


@pytest.mark.asyncio
async def test_workflow_steps():
    """Test que toutes les étapes du workflow sont exécutées."""
    config = {
        "configurable": {
            "thread_id": "test_workflow_session"
        }
    }
    
    message = HumanMessage(content="Write a story about: A brave kitten")
    
    response = await agent_graph.ainvoke(
        {"messages": [message]},
        config=config
    )
    
    # Vérifier que les étapes du workflow ont produit des résultats
    assert "grammar_suggestions" in response
    assert "tone_check_result" in response



