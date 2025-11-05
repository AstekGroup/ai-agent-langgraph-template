"""Pipeline séquentiel : Writer → Reviewer → Refiner avec LangGraph."""

from typing import Annotated
from typing_extensions import TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from .sub_agents import writer_node, reviewer_node, refiner_node


class AgentState(TypedDict):
    """État de l'agent LangGraph pour le pipeline séquentiel."""
    messages: Annotated[list[BaseMessage], "Les messages de la conversation"]
    generated_content: Annotated[str | None, "Contenu généré par le writer"]
    review_feedback: Annotated[str | None, "Feedback du reviewer"]
    final_content: Annotated[str | None, "Contenu final raffiné"]


def create_graph():
    """Crée et compile le graphe LangGraph pour le pipeline séquentiel."""
    # Créer le graphe
    workflow = StateGraph(AgentState)
    
    # Ajouter les nœuds dans l'ordre séquentiel
    workflow.add_node("writer", writer_node)
    workflow.add_node("reviewer", reviewer_node)
    workflow.add_node("refiner", refiner_node)
    
    # Définir le flux séquentiel
    workflow.set_entry_point("writer")
    workflow.add_edge("writer", "reviewer")
    workflow.add_edge("reviewer", "refiner")
    workflow.add_edge("refiner", END)
    
    # Compiler avec checkpoint pour la persistance
    memory = MemorySaver()
    return workflow.compile(checkpointer=memory)


# Instance globale du graphe
agent_graph = create_graph()



