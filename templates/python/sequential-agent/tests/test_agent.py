"""Tests pour l'agent séquentiel."""

import pytest
from langchain_core.messages import HumanMessage
from src.sequential_agent.agent import agent_graph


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
    
    message = HumanMessage(content="Write a short story about a robot")
    
    response = await agent_graph.ainvoke(
        {"messages": [message]},
        config=config
    )
    
    # Vérifier qu'on a reçu une réponse
    assert "messages" in response
    assert len(response["messages"]) > 0
    
    # Vérifier que le contenu final existe
    assert "final_content" in response
    assert response["final_content"] is not None


@pytest.mark.asyncio
async def test_pipeline_steps():
    """Test que toutes les étapes du pipeline sont exécutées."""
    config = {
        "configurable": {
            "thread_id": "test_pipeline_session"
        }
    }
    
    message = HumanMessage(content="Write a paragraph about Python")
    
    response = await agent_graph.ainvoke(
        {"messages": [message]},
        config=config
    )
    
    # Vérifier que chaque étape a produit un résultat
    assert "generated_content" in response
    assert "review_feedback" in response
    assert "final_content" in response



