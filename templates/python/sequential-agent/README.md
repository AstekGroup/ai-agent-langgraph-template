# Sequential Agent Template

Pipeline séquentiel d'agents LangGraph pour traitement en étapes : Writer → Reviewer → Refiner.

## Architecture

```
User → Runner → Writer → Reviewer → Refiner → Response
```

Chaque agent traite le résultat de l'agent précédent :
1. **Writer** : Génère le contenu initial
2. **Reviewer** : Examine et critique le contenu
3. **Refiner** : Améliore le contenu basé sur les commentaires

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
from src.sequential_agent.agent import agent_graph

# Configuration de la session
config = {
    "configurable": {
        "thread_id": "session001"
    }
}

# Créer un message
message = HumanMessage(content="Write a short story about a robot")

# Exécuter l'agent
response = agent_graph.invoke(
    {"messages": [message]},
    config=config
)

# Afficher le contenu final
print(response["final_content"])
```

### Mode streaming

```python
async for event in agent_graph.astream(
    {"messages": [HumanMessage(content="Write a short story about a robot")]},
    config={"configurable": {"thread_id": "session001"}},
    stream_mode="values"
):
    if "final_content" in event and event["final_content"]:
        print(event["final_content"])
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

Modifier les agents dans `src/sequential_agent/sub_agents.py` pour adapter le pipeline à vos besoins :
- Changer les instructions des agents
- Ajouter des étapes supplémentaires
- Modifier l'ordre des agents



