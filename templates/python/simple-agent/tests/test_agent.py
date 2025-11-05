"""Tests pour l'agent simple."""

import pytest
from langchain_core.messages import HumanMessage
from src.simple_agent.agent import agent_graph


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
    
    message = HumanMessage(content="Hello, what can you do?")
    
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


def test_weather_tool():
    """Test de l'outil météo."""
    from src.simple_agent.tools import get_weather
    
    # Test avec une ville connue
    result = get_weather.invoke({"city": "Paris", "units": "celsius"})
    assert result["status"] == "success"
    assert result["city"] == "Paris"
    assert "temperature" in result
    
    # Test avec une ville inconnue
    result = get_weather.invoke({"city": "UnknownCity", "units": "celsius"})
    assert result["status"] == "error"
    assert "message" in result


@pytest.mark.asyncio
async def test_agent_weather_query():
    """Test de l'agent avec une requête météo."""
    config = {
        "configurable": {
            "thread_id": "test_weather_session"
        }
    }
    
    message = HumanMessage(content="What's the weather in Paris?")
    
    response = await agent_graph.ainvoke(
        {"messages": [message]},
        config=config
    )
    
    # Vérifier qu'on a une réponse finale
    assert "messages" in response
    assert len(response["messages"]) > 0
    
    last_message = response["messages"][-1]
    assert hasattr(last_message, "content")



