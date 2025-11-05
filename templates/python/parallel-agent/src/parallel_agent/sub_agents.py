"""Agents de recherche parallèle et agent de fusion."""

import os
from pathlib import Path
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI

# Charger le fichier .env si disponible
env_path = Path(__file__).parent.parent.parent / '.env'
if env_path.exists():
    load_dotenv(env_path)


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


def create_researcher_1():
    """Crée le chercheur 1 spécialisé en énergies renouvelables."""
    llm = get_llm()
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a researcher specializing in renewable energy.

Research topic: renewable energy sources and latest trends

Your task:
1. Research the latest developments in renewable energy
2. Focus on solar, wind, and hydroelectric power
3. Summarize key findings concisely (2-3 sentences)
4. Output only the summary, no meta-commentary"""),
        MessagesPlaceholder(variable_name="messages"),
    ])
    
    chain = prompt | llm
    
    def researcher_node(state: dict):
        """Effectue la recherche sur les énergies renouvelables."""
        messages = state["messages"]
        response = chain.invoke({"messages": messages})
        state["renewable_energy_result"] = response.content
        return {"messages": [response], "renewable_energy_result": response.content}
    
    return researcher_node


def create_researcher_2():
    """Crée le chercheur 2 spécialisé en véhicules électriques."""
    llm = get_llm()
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a researcher specializing in electric vehicles.

Research topic: electric vehicle technology and market trends

Your task:
1. Research the latest developments in EV technology
2. Focus on battery technology, charging infrastructure, and market adoption
3. Summarize key findings concisely (2-3 sentences)
4. Output only the summary, no meta-commentary"""),
        MessagesPlaceholder(variable_name="messages"),
    ])
    
    chain = prompt | llm
    
    def researcher_node(state: dict):
        """Effectue la recherche sur les véhicules électriques."""
        messages = state["messages"]
        response = chain.invoke({"messages": messages})
        state["ev_technology_result"] = response.content
        return {"messages": [response], "ev_technology_result": response.content}
    
    return researcher_node


def create_researcher_3():
    """Crée le chercheur 3 spécialisé en capture de carbone."""
    llm = get_llm()
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a researcher specializing in carbon capture.

Research topic: carbon capture and storage methods

Your task:
1. Research current carbon capture technologies
2. Focus on effectiveness, costs, and scalability
3. Summarize key findings concisely (2-3 sentences)
4. Output only the summary, no meta-commentary"""),
        MessagesPlaceholder(variable_name="messages"),
    ])
    
    chain = prompt | llm
    
    def researcher_node(state: dict):
        """Effectue la recherche sur la capture de carbone."""
        messages = state["messages"]
        response = chain.invoke({"messages": messages})
        state["carbon_capture_result"] = response.content
        return {"messages": [response], "carbon_capture_result": response.content}
    
    return researcher_node


def create_merger_agent():
    """Crée l'agent de fusion qui synthétise les résultats."""
    llm = get_llm()
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a synthesis specialist.

Your task:
1. Review the research results from parallel researchers
2. Synthesize these findings into a coherent report
3. Structure your response with:
   - Introduction
   - Key findings from each area
   - Connections and relationships between findings
   - Conclusion

Be comprehensive but concise."""),
        MessagesPlaceholder(variable_name="messages"),
    ])
    
    chain = prompt | llm
    
    def merger_node(state: dict):
        """Fusionne les résultats de recherche."""
        # Construire le contexte avec tous les résultats
        synthesis_context = []
        if "renewable_energy_result" in state:
            synthesis_context.append(f"Renewable Energy: {state['renewable_energy_result']}")
        if "ev_technology_result" in state:
            synthesis_context.append(f"Electric Vehicles: {state['ev_technology_result']}")
        if "carbon_capture_result" in state:
            synthesis_context.append(f"Carbon Capture: {state['carbon_capture_result']}")
        
        messages = state["messages"].copy()
        if synthesis_context:
            messages.append(
                SystemMessage(content="Research results:\n" + "\n".join(synthesis_context))
            )
        
        # Pour Gemini, s'assurer que les messages se terminent par un message utilisateur
        provider = os.getenv("LLM_PROVIDER", "openai").lower()
        if provider == "google":
            # Convertir le dernier SystemMessage en HumanMessage pour Gemini
            if messages and isinstance(messages[-1], SystemMessage):
                last_msg = messages.pop()
                messages.append(
                    HumanMessage(content=last_msg.content)
                )
            # S'assurer qu'il y a un message utilisateur à la fin
            elif not messages or not isinstance(messages[-1], HumanMessage):
                messages.append(
                    HumanMessage(content="Please synthesize these research results.")
                )
        
        response = chain.invoke({"messages": messages})
        state["synthesis_report"] = response.content
        return {"messages": [response], "synthesis_report": response.content}
    
    return merger_node


# Créer les nœuds des agents
researcher_1 = create_researcher_1()
researcher_2 = create_researcher_2()
researcher_3 = create_researcher_3()
merger_agent = create_merger_agent()

