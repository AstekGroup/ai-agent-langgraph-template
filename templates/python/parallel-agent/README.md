# Parallel Agent Template

Pipeline parallèle d'agents LangGraph : plusieurs chercheurs exécutent leurs recherches en parallèle, puis un agent de fusion synthétise les résultats.

## Architecture

```
User → Runner → [Researcher 1, Researcher 2, Researcher 3] (parallèle) → Merger → Response
```

Chaque chercheur traite indépendamment :
1. **Researcher 1** : Recherche sur les énergies renouvelables
2. **Researcher 2** : Recherche sur les véhicules électriques
3. **Researcher 3** : Recherche sur la capture de carbone
4. **Merger** : Synthétise tous les résultats en un rapport cohérent

## Installation

```bash
# Avec uv (recommandé)
uv sync

# Ou avec pip
pip install -e .
```

## Configuration

```bash
cp env.example .env
# Éditer .env avec vos valeurs (OPENAI_API_KEY ou ANTHROPIC_API_KEY)
```

## Utilisation

### Mode interactif

```bash
python run.py
```

### Utilisation programmatique

```python
from langchain_core.messages import HumanMessage
from src.parallel_agent.agent import agent_graph

# Configuration de la session
config = {
    "configurable": {
        "thread_id": "session001"
    }
}

# Créer un message
message = HumanMessage(content="Research climate solutions")

# Exécuter l'agent
response = agent_graph.invoke(
    {"messages": [message]},
    config=config
)

# Afficher le rapport de synthèse
print(response["synthesis_report"])
```

### Mode streaming

```python
async for event in agent_graph.astream(
    {"messages": [HumanMessage(content="Research climate solutions")]},
    config={"configurable": {"thread_id": "session001"}},
    stream_mode="values"
):
    if "synthesis_report" in event and event["synthesis_report"]:
        print(event["synthesis_report"])
```

## Tests

```bash
pytest tests/
```

## Déploiement

```bash
cd deployment
python deploy.py --create
```

## Personnalisation

Modifier les chercheurs dans `src/parallel_agent/sub_agents.py` pour adapter aux besoins :
- Ajouter ou supprimer des chercheurs
- Modifier les domaines de recherche
- Personnaliser l'agent de fusion



