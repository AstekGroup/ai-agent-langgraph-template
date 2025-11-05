"""Pipeline parallèle : Recherche parallèle → Fusion avec LangGraph."""

from typing import Annotated
from typing_extensions import TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from .sub_agents import researcher_1, researcher_2, researcher_3, merger_agent


class AgentState(TypedDict):
    """État de l'agent LangGraph pour le pipeline parallèle."""
    messages: Annotated[list[BaseMessage], "Les messages de la conversation"]
    renewable_energy_result: Annotated[str | None, "Résultat du chercheur 1"]
    ev_technology_result: Annotated[str | None, "Résultat du chercheur 2"]
    carbon_capture_result: Annotated[str | None, "Résultat du chercheur 3"]
    synthesis_report: Annotated[str | None, "Rapport de synthèse final"]


def parallel_research_node(state: AgentState):
    """Nœud qui exécute les recherches en parallèle."""
    # Dans LangGraph, on peut utiliser un nœud qui appelle plusieurs sous-graphes
    # Pour simplifier, on exécute les trois chercheurs séquentiellement
    # mais dans un vrai cas, on utiliserait asyncio pour la parallélisation
    
    # Exécuter les trois chercheurs
    state_1 = researcher_1(state)
    state_2 = researcher_2(state)
    state_3 = researcher_3(state)
    
    # Fusionner les résultats dans l'état
    return {
        **state_1,
        **state_2,
        **state_3,
    }


def create_graph():
    """Crée et compile le graphe LangGraph pour le pipeline parallèle."""
    # Créer le graphe
    workflow = StateGraph(AgentState)
    
    # Ajouter les nœuds
    workflow.add_node("parallel_research", parallel_research_node)
    workflow.add_node("merger", merger_agent)
    
    # Définir le flux : recherche parallèle puis fusion
    workflow.set_entry_point("parallel_research")
    workflow.add_edge("parallel_research", "merger")
    workflow.add_edge("merger", END)
    
    # Compiler avec checkpoint pour la persistance
    memory = MemorySaver()
    return workflow.compile(checkpointer=memory)


# Instance globale du graphe
agent_graph = create_graph()



