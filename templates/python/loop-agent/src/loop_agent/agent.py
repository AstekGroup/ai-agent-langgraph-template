"""Pipeline avec boucle d'amélioration : Initial → [Critic → Refiner]×N avec LangGraph."""

import os
from typing import Annotated, Literal
from typing_extensions import TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from .sub_agents import initial_writer, critic_agent, refiner_agent


class AgentState(TypedDict):
    """État de l'agent LangGraph pour la boucle d'amélioration."""
    messages: Annotated[list[BaseMessage], "Les messages de la conversation"]
    current_document: Annotated[str | None, "Document actuel"]
    criticism: Annotated[str | None, "Critique du document"]
    iteration: Annotated[int, "Numéro d'itération"]
    should_exit: Annotated[bool, "Indique si on doit sortir de la boucle"]


def should_continue_loop(state: AgentState) -> Literal["critic", "end"]:
    """Détermine si on doit continuer la boucle ou terminer."""
    max_iterations = int(os.getenv("MAX_ITERATIONS", "5"))
    
    # Sortir si on a atteint le maximum d'itérations
    if state.get("iteration", 0) >= max_iterations:
        return "end"
    
    # Sortir si l'agent refiner a indiqué qu'on doit sortir
    if state.get("should_exit", False):
        return "end"
    
    # Sinon continuer avec le critique
    return "critic"


def create_graph():
    """Crée et compile le graphe LangGraph pour la boucle d'amélioration."""
    # Créer le graphe
    workflow = StateGraph(AgentState)
    
    # Ajouter les nœuds
    workflow.add_node("initial_writer", initial_writer)
    workflow.add_node("critic", critic_agent)
    workflow.add_node("refiner", refiner_agent)
    
    # Définir le flux
    workflow.set_entry_point("initial_writer")
    
    # Après le writer initial, aller au critique
    workflow.add_edge("initial_writer", "critic")
    
    # Boucle : critique → refiner → condition
    workflow.add_edge("critic", "refiner")
    workflow.add_conditional_edges(
        "refiner",
        should_continue_loop,
        {
            "critic": "critic",
            "end": END,
        }
    )
    
    # Compiler avec checkpoint pour la persistance
    memory = MemorySaver()
    return workflow.compile(checkpointer=memory)


# Instance globale du graphe
agent_graph = create_graph()



