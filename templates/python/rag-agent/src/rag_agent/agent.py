"""Agent avec RAG (Retrieval-Augmented Generation) pour recherche contextuelle."""

import os
from pathlib import Path
import json
from typing import Annotated, Literal
from typing_extensions import TypedDict

from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.retrievers import BaseRetriever
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.tools import tool
from langchain_core.documents import Document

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


def get_retriever() -> BaseRetriever:
    """Crée et retourne le retriever RAG."""
    # Créer les embeddings
    embedding_provider = os.getenv("EMBEDDING_PROVIDER", "openai").lower()
    embedding_model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    
    if embedding_provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key or api_key == "your-openai-api-key-here":
            # Pour les tests, utiliser une clé factice si nécessaire
            # En production, cela devrait être une vraie clé
            raise ValueError("OPENAI_API_KEY must be set for embeddings. Please set it in your .env file.")
        embeddings = OpenAIEmbeddings(model=embedding_model, api_key=api_key)
    else:
        raise ValueError(f"Unsupported embedding provider: {embedding_provider}")
    
    # Créer le vecteur store (ChromaDB par défaut)
    store_type = os.getenv("RAG_VECTOR_STORE_TYPE", "chroma").lower()
    persist_directory = os.getenv("RAG_PERSIST_DIRECTORY", "./chroma_db")
    
    if store_type == "chroma":
        # Créer ou charger le vecteur store ChromaDB
        vectorstore = Chroma(
            persist_directory=persist_directory,
            embedding_function=embeddings
        )
        
        # Si le store est vide, créer quelques documents d'exemple
        if vectorstore._collection.count() == 0:
            # Documents d'exemple
            sample_docs = [
                Document(page_content="LangGraph est un framework pour construire des agents avec des graphes d'état."),
                Document(page_content="LangChain permet d'intégrer des LLM avec des outils et des données."),
                Document(page_content="Les agents peuvent utiliser des outils pour interagir avec l'environnement."),
            ]
            vectorstore.add_documents(sample_docs)
        
        return vectorstore.as_retriever(search_kwargs={"k": 3})
    else:
        raise ValueError(f"Unsupported vector store type: {store_type}")


def create_retrieval_tool(retriever: BaseRetriever):
    """Crée l'outil de récupération RAG."""
    @tool
    def retrieve_documentation(query: str) -> str:
        """
        Retrieve relevant documentation and reference materials from the RAG corpus.
        
        Args:
            query: The search query to find relevant documents
        
        Returns:
            Concatenated text from relevant documents
        """
        docs = retriever.get_relevant_documents(query)
        return "\n\n".join([doc.page_content for doc in docs])
    
    return retrieve_documentation


class AgentState(TypedDict):
    """État de l'agent LangGraph pour RAG."""
    messages: Annotated[list[BaseMessage], "Les messages de la conversation"]


def create_agent_node(llm, tools_list):
    """Crée le nœud agent avec les outils RAG."""
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a documentation assistant powered by RAG (Retrieval-Augmented Generation).

Your capabilities:
1. Answer questions using information from the RAG corpus
2. Retrieve relevant documentation using the retrieve_documentation tool
3. Provide accurate answers with proper citations
4. Acknowledge when information is not available in the corpus

Guidelines:
- Always use the retrieve_documentation tool when answering questions
- Cite your sources when referencing retrieved information
- If information is not found, clearly state that
- Be concise but comprehensive in your answers"""),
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
    """Crée et compile le graphe LangGraph avec RAG."""
    llm = get_llm()
    # Créer le retriever de manière lazy pour éviter les erreurs à l'import
    try:
        retriever = get_retriever()
    except (ValueError, ImportError) as e:
        # Si les embeddings ne sont pas configurés, créer un retriever factice
        # pour permettre l'import mais les tests échoueront si nécessaire
        print(f"⚠️  Warning: {e}")
        # Créer un vecteur store minimal pour les tests
        from langchain_core.documents import Document
        from langchain_core.retrievers import BaseRetriever
        
        class DummyRetriever(BaseRetriever):
            def _get_relevant_documents(self, query: str):
                return [Document(page_content="LangGraph is a framework for building stateful agents.")]
        
        retriever = DummyRetriever()
    
    # Créer l'outil de récupération
    retrieval_tool = create_retrieval_tool(retriever)
    tools = [retrieval_tool]
    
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

