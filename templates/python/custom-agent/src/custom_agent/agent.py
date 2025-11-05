"""Agent personnalisé avec logique d'orchestration avancée utilisant LangGraph."""

import os
from typing import Annotated, Literal
from typing_extensions import TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from .sub_agents import (
    story_generator,
    critic,
    reviser,
    grammar_check,
    tone_check
)


class AgentState(TypedDict):
    """État de l'agent LangGraph personnalisé."""
    messages: Annotated[list[BaseMessage], "Les messages de la conversation"]
    current_story: Annotated[str | None, "Histoire actuelle"]
    criticism: Annotated[str | None, "Critique"]
    grammar_suggestions: Annotated[str | None, "Suggestions grammaticales"]
    tone_check_result: Annotated[str | None, "Résultat de vérification du ton"]
    iteration: Annotated[int, "Numéro d'itération dans la boucle critique/revision"]
    regeneration_count: Annotated[int, "Nombre de régénérations de l'histoire"]


def should_continue_critic_loop(state: AgentState) -> Literal["critic", "end"]:
    """Détermine si on doit continuer la boucle critique/revision."""
    max_iterations = int(os.getenv("MAX_ITERATIONS", "2"))
    
    if state.get("iteration", 0) >= max_iterations:
        return "end"
    
    # Sortir si la critique indique qu'il n'y a pas d'améliorations majeures
    criticism = state.get("criticism", "")
    if "no major" in criticism.lower() or "good" in criticism.lower():
        return "end"
    
    return "critic"


def should_regenerate_story(state: AgentState) -> Literal["regenerate", "end"]:
    """Détermine si on doit régénérer l'histoire basé sur le ton."""
    tone_result = state.get("tone_check_result", "")
    regeneration_count = state.get("regeneration_count", 0)
    
    # Limiter les régénérations pour éviter les boucles infinies
    if regeneration_count >= 2:
        return "end"
    
    if tone_result == "negative":
        return "regenerate"
    
    return "end"


def create_graph():
    """Crée et compile le graphe LangGraph personnalisé."""
    # Créer le graphe
    workflow = StateGraph(AgentState)
    
    # Ajouter tous les nœuds
    workflow.add_node("story_generator", story_generator)
    workflow.add_node("critic", critic)
    workflow.add_node("reviser", reviser)
    workflow.add_node("grammar_check", grammar_check)
    workflow.add_node("tone_check", tone_check)
    
    # Définir le flux
    workflow.set_entry_point("story_generator")
    
    # Après la génération initiale, entrer dans la boucle critique/revision
    workflow.add_edge("story_generator", "critic")
    
    # Boucle critique/revision
    workflow.add_edge("critic", "reviser")
    workflow.add_conditional_edges(
        "reviser",
        should_continue_critic_loop,
        {
            "critic": "critic",
            "end": "grammar_check",
        }
    )
    
    # Après la boucle, vérification grammaire puis ton
    workflow.add_edge("grammar_check", "tone_check")
    
    # Condition de régénération basée sur le ton
    workflow.add_conditional_edges(
        "tone_check",
        should_regenerate_story,
        {
            "regenerate": "story_generator",
            "end": END,
        }
    )
    
    # Compiler avec checkpoint pour la persistance
    memory = MemorySaver()
    return workflow.compile(checkpointer=memory)


# Instance globale du graphe
agent_graph = create_graph()



