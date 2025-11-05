"""Agents spécialisés pour le pipeline séquentiel."""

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


def create_writer_agent():
    """Crée l'agent Writer qui génère le contenu initial."""
    llm = get_llm()
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a creative writer.

Your task:
1. Understand the user's request for content
2. Generate initial content based on the request
3. Output only the content, no explanations or meta-commentary

The content should be:
- Relevant to the user's request
- Well-structured
- Engaging

Output the content directly without any preamble."""),
        MessagesPlaceholder(variable_name="messages"),
    ])
    
    chain = prompt | llm
    
    def writer_node(state: dict):
        """Génère le contenu initial."""
        messages = state["messages"]
        response = chain.invoke({"messages": messages})
        # Stocker le contenu généré dans l'état
        state["generated_content"] = response.content
        return {"messages": [response], "generated_content": response.content}
    
    return writer_node


def create_reviewer_agent():
    """Crée l'agent Reviewer qui examine et critique le contenu."""
    llm = get_llm()
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a content reviewer.

Your task:
1. Review the content stored in state with key 'generated_content'
2. Identify strengths and areas for improvement
3. Provide constructive feedback

Focus on:
- Clarity and coherence
- Grammar and style
- Engagement and relevance
- Overall quality

Output your review as concise bullet points."""),
        MessagesPlaceholder(variable_name="messages"),
    ])
    
    chain = prompt | llm
    
    def reviewer_node(state: dict):
        """Examine et critique le contenu."""
        # Ajouter le contenu généré au contexte via un message système
        review_messages = state["messages"].copy()
        if "generated_content" in state:
            review_messages.append(
                SystemMessage(content=f"Content to review: {state['generated_content']}")
            )
        
        # Pour Gemini, s'assurer que les messages se terminent par un message utilisateur
        provider = os.getenv("LLM_PROVIDER", "openai").lower()
        if provider == "google":
            # Convertir le dernier SystemMessage en HumanMessage pour Gemini
            if review_messages and isinstance(review_messages[-1], SystemMessage):
                last_msg = review_messages.pop()
                review_messages.append(
                    HumanMessage(content=last_msg.content)
                )
            # S'assurer qu'il y a un message utilisateur à la fin
            elif not review_messages or not isinstance(review_messages[-1], HumanMessage):
                review_messages.append(
                    HumanMessage(content="Please review the content.")
                )
        
        response = chain.invoke({"messages": review_messages})
        state["review_feedback"] = response.content
        return {"messages": [response], "review_feedback": response.content}
    
    return reviewer_node


def create_refiner_agent():
    """Crée l'agent Refiner qui améliore le contenu."""
    llm = get_llm()
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a content refiner.

Your task:
1. Read the original content from state key 'generated_content'
2. Read the review feedback from state key 'review_feedback'
3. Refine the content based on the feedback
4. Improve clarity, fix issues, and enhance quality

Output only the refined content, no explanations."""),
        MessagesPlaceholder(variable_name="messages"),
    ])
    
    chain = prompt | llm
    
    def refiner_node(state: dict):
        """Raffine le contenu basé sur les commentaires."""
        # Ajouter le contenu et les commentaires au contexte via un message système
        refine_messages = state["messages"].copy()
        if "generated_content" in state and "review_feedback" in state:
            refine_messages.append(
                SystemMessage(content=f"Original content: {state['generated_content']}\n\nReview feedback: {state['review_feedback']}")
            )
        
        # Pour Gemini, s'assurer que les messages se terminent par un message utilisateur
        provider = os.getenv("LLM_PROVIDER", "openai").lower()
        if provider == "google":
            # Convertir le dernier SystemMessage en HumanMessage pour Gemini
            if refine_messages and isinstance(refine_messages[-1], SystemMessage):
                last_msg = refine_messages.pop()
                refine_messages.append(
                    HumanMessage(content=last_msg.content)
                )
            # S'assurer qu'il y a un message utilisateur à la fin
            elif not refine_messages or not isinstance(refine_messages[-1], HumanMessage):
                refine_messages.append(
                    HumanMessage(content="Please refine the content based on the feedback.")
                )
        
        response = chain.invoke({"messages": refine_messages})
        state["final_content"] = response.content
        return {"messages": [response], "final_content": response.content}
    
    return refiner_node


# Créer les nœuds des agents
writer_node = create_writer_agent()
reviewer_node = create_reviewer_agent()
refiner_node = create_refiner_agent()

