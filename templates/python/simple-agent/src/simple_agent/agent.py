"""Agent principal simple avec capacité météo utilisant LangGraph."""

import os
from pathlib import Path
from typing import Annotated, Literal
from typing_extensions import TypedDict

from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
import json
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver

from .tools import tools

# Charger le fichier .env si disponible
env_path = Path(__file__).parent.parent.parent / '.env'
if env_path.exists():
    load_dotenv(env_path)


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
    elif provider == "google":
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GOOGLE_API_KEY must be set when using Google")
        # Configuration spécifique pour Gemini avec support des tool calls
        return ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=api_key,
            convert_system_message_to_human=True,
            temperature=0.7
        )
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
        provider = os.getenv("LLM_PROVIDER", "openai").lower()
        
        # Pour Gemini, convertir les ToolMessages en HumanMessage avec le contenu en texte
        if provider == "google":
            processed_messages = []
            for msg in messages:
                if isinstance(msg, ToolMessage):
                    # Convertir ToolMessage en HumanMessage pour Gemini
                    # Le contenu du ToolMessage devient le texte du HumanMessage
                    content = msg.content
                    if isinstance(content, dict):
                        content = json.dumps(content, ensure_ascii=False)
                    elif content is None:
                        content = ""
                    processed_messages.append(HumanMessage(content=f"Tool result: {content}"))
                else:
                    processed_messages.append(msg)
            messages = processed_messages
        
        try:
            response = chain.invoke({"messages": messages})
            return {"messages": [response]}
        except Exception as e:
            # Gérer les erreurs spécifiques à Gemini liées aux messages
            if provider == "google" and ("contents" in str(e).lower() or "invalid argument" in str(e).lower()):
                # Dernière tentative : filtrer les messages vides
                filtered_messages = []
                for msg in messages:
                    if hasattr(msg, 'content'):
                        if msg.content is not None and str(msg.content).strip():
                            filtered_messages.append(msg)
                    elif not isinstance(msg, ToolMessage):
                        filtered_messages.append(msg)
                
                if filtered_messages:
                    try:
                        response = chain.invoke({"messages": filtered_messages})
                        return {"messages": [response]}
                    except Exception as e2:
                        print(f"⚠️  Attention: Erreur avec Gemini: {e2}")
                        raise
            raise
    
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

