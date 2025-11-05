"""Tests pour l'agent parallèle."""

import pytest
from langchain_core.messages import HumanMessage
from src.parallel_agent.agent import agent_graph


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
    
    message = HumanMessage(content="Research climate solutions")
    
    response = await agent_graph.ainvoke(
        {"messages": [message]},
        config=config
    )
    
    # Vérifier qu'on a reçu une réponse
    assert "messages" in response
    assert len(response["messages"]) > 0
    
    # Vérifier que le rapport de synthèse existe
    assert "synthesis_report" in response
    assert response["synthesis_report"] is not None


@pytest.mark.asyncio
async def test_parallel_research():
    """Test que toutes les recherches parallèles sont effectuées."""
    config = {
        "configurable": {
            "thread_id": "test_parallel_session"
        }
    }
    
    message = HumanMessage(content="Research sustainable technologies")
    
    response = await agent_graph.ainvoke(
        {"messages": [message]},
        config=config
    )
    
    # Vérifier que chaque recherche a produit un résultat
    assert "renewable_energy_result" in response
    assert "ev_technology_result" in response
    assert "carbon_capture_result" in response
    assert "synthesis_report" in response



