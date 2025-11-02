"""Sous-agents pour l'agent personnalisé."""

import os
from langchain_core.messages import BaseMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic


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
        messages = state["messages"]
        response = chain.invoke({"messages": messages})
        state["current_story"] = response.content
        return {"messages": [response], "current_story": response.content}
    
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
        messages = state["messages"]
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
        messages = state["messages"]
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
        messages = state["messages"]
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
        messages = state["messages"]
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

