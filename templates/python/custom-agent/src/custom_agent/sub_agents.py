"""Sous-agents pour l'agent personnalisé."""

import os
from pathlib import Path
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI

# Charger le fichier .env si disponible
env_path = Path(__file__).parent.parent.parent / '.env'
if env_path.exists():
    load_dotenv(env_path)


def ensure_human_message_at_end(messages):
    """S'assure que les messages se terminent par un HumanMessage pour Gemini."""
    provider = os.getenv("LLM_PROVIDER", "openai").lower()
    if provider == "google":
        messages = list(messages) if messages else []
        # Vérifier si le dernier message est un HumanMessage
        if not messages or not isinstance(messages[-1], HumanMessage):
            # Ajouter un HumanMessage vide si nécessaire
            messages.append(HumanMessage(content="Please proceed."))
        return messages
    return messages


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


def create_story_generator():
    """Crée l'agent générateur d'histoire."""
    llm = get_llm()
    prompt = ChatPromptTemplate.from_messages([
        ("system", """Write a short story (around 100 words) on the topic provided by the user.
Be creative and engaging."""),
        MessagesPlaceholder(variable_name="messages"),
    ])
    
    chain = prompt | llm
    
    def story_node(state: dict):
        """Génère l'histoire initiale."""
        messages = ensure_human_message_at_end(state["messages"])
        response = chain.invoke({"messages": messages})
        state["current_story"] = response.content
        # Incrémenter le compteur de régénération si ce n'est pas la première génération
        regeneration_count = state.get("regeneration_count", 0)
        if regeneration_count > 0 or "current_story" in state:
            regeneration_count += 1
        return {
            "messages": [response],
            "current_story": response.content,
            "regeneration_count": regeneration_count
        }
    
    return story_node


def create_critic():
    """Crée l'agent critique."""
    llm = get_llm()
    
    def critic_node(state: dict):
        """Critique l'histoire."""
        current_story = state.get("current_story", "")
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", f"""Review the story provided below. 
Provide 1-2 sentences of constructive criticism on how to improve it. Focus on plot or character.

Story:
{current_story}"""),
            MessagesPlaceholder(variable_name="messages"),
        ])
        
        chain = prompt | llm
        messages = ensure_human_message_at_end(state["messages"])
        response = chain.invoke({"messages": messages})
        state["criticism"] = response.content
        return {"messages": [response], "criticism": response.content}
    
    return critic_node


def create_reviser():
    """Crée l'agent réviseur."""
    llm = get_llm()
    
    def reviser_node(state: dict):
        """Révise l'histoire basé sur la critique."""
        current_story = state.get("current_story", "")
        criticism = state.get("criticism", "")
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", f"""Revise the story provided below, based on the criticism.

Story:
{current_story}

Criticism:
{criticism}

Output only the revised story."""),
            MessagesPlaceholder(variable_name="messages"),
        ])
        
        chain = prompt | llm
        messages = ensure_human_message_at_end(state["messages"])
        response = chain.invoke({"messages": messages})
        state["current_story"] = response.content
        return {"messages": [response], "current_story": response.content}
    
    return reviser_node


def create_grammar_check():
    """Crée l'agent de vérification grammaticale."""
    llm = get_llm()
    
    def grammar_node(state: dict):
        """Vérifie la grammaire."""
        current_story = state.get("current_story", "")
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", f"""Check the grammar of the story provided below.

Story:
{current_story}

Output only the suggested corrections as a list, or output 'Grammar is good!' if there are no errors."""),
            MessagesPlaceholder(variable_name="messages"),
        ])
        
        chain = prompt | llm
        messages = ensure_human_message_at_end(state["messages"])
        response = chain.invoke({"messages": messages})
        state["grammar_suggestions"] = response.content
        return {"messages": [response], "grammar_suggestions": response.content}
    
    return grammar_node


def create_tone_check():
    """Crée l'agent de vérification du ton."""
    llm = get_llm()
    
    def tone_node(state: dict):
        """Analyse le ton."""
        current_story = state.get("current_story", "")
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", f"""Analyze the tone of the story provided below.

Story:
{current_story}

Output only one word: 'positive' if the tone is generally positive, 'negative' if generally negative, or 'neutral' otherwise."""),
            MessagesPlaceholder(variable_name="messages"),
        ])
        
        chain = prompt | llm
        messages = ensure_human_message_at_end(state["messages"])
        response = chain.invoke({"messages": messages})
        tone_result = response.content.strip().lower()
        state["tone_check_result"] = tone_result
        return {"messages": [response], "tone_check_result": tone_result}
    
    return tone_node


# Créer les nœuds des agents
story_generator = create_story_generator()
critic = create_critic()
reviser = create_reviser()
grammar_check = create_grammar_check()
tone_check = create_tone_check()

