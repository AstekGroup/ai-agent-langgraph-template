"""Agents pour la boucle d'amélioration."""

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


def create_initial_writer():
    """Crée l'agent initial qui génère le premier draft."""
    llm = get_llm()
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a creative writer.

Your task:
1. Read the topic from the user message
2. Write the first draft of a short story (2-4 sentences)
3. Output only the story text, no introductions or explanations

Be creative and engaging."""),
        MessagesPlaceholder(variable_name="messages"),
    ])
    
    chain = prompt | llm
    
    def writer_node(state: dict):
        """Génère le premier draft."""
        messages = ensure_human_message_at_end(state["messages"])
        response = chain.invoke({"messages": messages})
        state["current_document"] = response.content
        state["iteration"] = 0
        return {"messages": [response], "current_document": response.content, "iteration": 0}
    
    return writer_node


def create_critic_agent():
    """Crée l'agent critique qui examine le contenu."""
    llm = get_llm()
    
    def critic_node(state: dict):
        """Critique le contenu actuel."""
        current_doc = state.get("current_document", "")
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", f"""You are a constructive critic reviewing a short document.

Current document:
```
{current_doc}
```

Your task:
1. Review the document for clarity, engagement, and coherence
2. IF you identify 1-2 clear and actionable improvements, provide specific suggestions
3. ELSE IF the document is coherent and addresses the topic adequately, respond exactly: "No major issues found."

Output only the critique OR the exact completion phrase."""),
            MessagesPlaceholder(variable_name="messages"),
        ])
        
        chain = prompt | llm
        messages = ensure_human_message_at_end(state["messages"])
        response = chain.invoke({"messages": messages})
        state["criticism"] = response.content
        return {"messages": [response], "criticism": response.content}
    
    return critic_node


def create_refiner_agent():
    """Crée l'agent refiner qui améliore le contenu."""
    llm = get_llm()
    
    def refiner_node(state: dict):
        """Raffine le contenu ou indique qu'on peut sortir."""
        current_doc = state.get("current_document", "")
        criticism = state.get("criticism", "")
        
        # Vérifier si on doit sortir de la boucle
        if "No major issues found" in criticism:
            state["should_exit"] = True
            return {"should_exit": True}
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", f"""You are a creative writer refining a document.

Current document:
```
{current_doc}
```

Critique:
{criticism}

Your task:
- Apply the suggestions to improve the document
- Output only the refined document text"""),
            MessagesPlaceholder(variable_name="messages"),
        ])
        
        chain = prompt | llm
        messages = ensure_human_message_at_end(state["messages"])
        response = chain.invoke({"messages": messages})
        state["current_document"] = response.content
        state["iteration"] = state.get("iteration", 0) + 1
        state["should_exit"] = False
        return {
            "messages": [response],
            "current_document": response.content,
            "iteration": state.get("iteration", 0) + 1,
            "should_exit": False
        }
    
    return refiner_node


# Créer les nœuds des agents
initial_writer = create_initial_writer()
critic_agent = create_critic_agent()
refiner_agent = create_refiner_agent()

