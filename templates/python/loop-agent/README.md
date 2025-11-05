# Loop Agent Template

Boucle d'amélioration itérative LangGraph : Critic → Refiner jusqu'à satisfaction ou limite d'itérations.

## Architecture

```
User → Runner → Initial Writer → [Critic → Refiner]×N → Response
```

Le processus :
1. **Initial Writer** : Génère le premier draft
2. **Boucle** (jusqu'à max_iterations ou satisfaction) :
   - **Critic** : Examine le document et fournit des suggestions
   - **Refiner** : Améliore le document basé sur les suggestions
   - Si "No major issues found", sort de la boucle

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
# Optionnel : modifier MAX_ITERATIONS (défaut: 5)
```

## Utilisation

### Mode interactif

```bash
python run.py
```

### Utilisation programmatique

```python
from langchain_core.messages import HumanMessage
from src.loop_agent.agent import agent_graph

# Configuration de la session
config = {
    "configurable": {
        "thread_id": "session001"
    }
}

# Créer un message avec un sujet
message = HumanMessage(content="Write a story about: A brave kitten exploring a haunted house")

# Exécuter l'agent
response = agent_graph.invoke(
    {"messages": [message]},
    config=config
)

# Afficher le document final
print(response["current_document"])
```

### Mode streaming

```python
async for event in agent_graph.astream(
    {"messages": [HumanMessage(content="Write a story about: A brave kitten")]},
    config={"configurable": {"thread_id": "session001"}},
    stream_mode="values"
):
    if "current_document" in event:
        print(f"Iteration {event.get('iteration', 0)}: {event['current_document']}")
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

Modifier les agents dans `src/loop_agent/sub_agents.py` pour adapter :
- Les critères de qualité dans le critique
- La logique de refinement
- Le nombre maximum d'itérations (via MAX_ITERATIONS)

## Cas d'usage

- Refinement de contenu
- Optimisation itérative
- Amélioration jusqu'à critères de qualité



