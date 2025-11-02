"""Agent principal simple avec capacité météo utilisant LangGraph."""

import os
from typing import Annotated, Literal
from typing_extensions import TypedDict

from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver

from .tools import tools


class AgentState(TypedDict):
    """État de l'agent LangGraph."""
    messages: Annotated[list[BaseMessage], "Les messages de la conversation"]


def get_llm():
    """Crée et retourne le modèle LLM selon la configuration."""
    provider = os.getenv("LLM_PROVIDER", "openai").lower()
    model_name = os.getenv("LLM_MODEL", "gpt-4o-mini")
    
    if provider == "anthropic":
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY must be set when using Anthropic")
        return ChatAnthropic(model=model_name, api_key=api_key)
    else:  # openai par défaut
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY must be set when using OpenAI")
        return ChatOpenAI(model=model_name, api_key=api_key)


def create_agent_node(llm, tools_list):
    """Crée le nœud agent avec les outils."""
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a helpful assistant that can provide weather information.

When users ask about the weather:
1. Identify the city name from their query
2. Use the get_weather tool to retrieve weather information
3. Present the information in a friendly and clear manner

Be concise and helpful. If you don't have weather information for a city, apologize and suggest checking a weather service directly."""),
        MessagesPlaceholder(variable_name="messages"),
    ])
    
    bound_tools = llm.bind_tools(tools_list)
    chain = prompt | bound_tools
    
    def agent_node(state: AgentState):
        """Nœud agent qui traite les messages."""
        messages = state["messages"]
        response = chain.invoke({"messages": messages})
        return {"messages": [response]}
    
    return agent_node


def should_continue(state: AgentState) -> Literal["tools", "end"]:
    """Détermine si on doit appeler les outils ou terminer."""
    messages = state["messages"]
    last_message = messages[-1]
    
    # Si le dernier message a des tool_calls, on appelle les outils
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"
    return "end"


def create_graph():
    """Crée et compile le graphe LangGraph."""
    llm = get_llm()
    
    # Créer le graphe
    workflow = StateGraph(AgentState)
    
    # Ajouter le nœud agent
    agent_node = create_agent_node(llm, tools)
    workflow.add_node("agent", agent_node)
    
    # Ajouter le nœud outils
    tool_node = ToolNode(tools)
    workflow.add_node("tools", tool_node)
    
    # Ajouter les arêtes
    workflow.set_entry_point("agent")
    
    # Condition de continuation
    workflow.add_conditional_edges(
        "agent",
        should_continue,
        {
            "tools": "tools",
            "end": END,
        }
    )
    
    # Retour depuis les outils vers l'agent
    workflow.add_edge("tools", "agent")
    
    # Compiler avec checkpoint pour la persistance
    memory = MemorySaver()
    return workflow.compile(checkpointer=memory)


# Instance globale du graphe
agent_graph = create_graph()

