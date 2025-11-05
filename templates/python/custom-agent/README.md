# Custom Agent Template

Agent personnalisé LangGraph avec logique d'orchestration avancée et workflow conditionnel.

## Architecture

```
User → Story Generator → [Critic → Reviser]×N → Grammar Check → Tone Check → [Regenerate if negative] → Response
```

Le workflow personnalisé :
1. **Story Generator** : Génère l'histoire initiale
2. **Boucle Critique/Revision** (max_iterations) :
   - **Critic** : Critique l'histoire
   - **Reviser** : Révise basé sur la critique
3. **Grammar Check** : Vérifie la grammaire
4. **Tone Check** : Analyse le ton
5. **Condition** : Si le ton est négatif, régénère l'histoire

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
# Optionnel : modifier MAX_ITERATIONS (défaut: 2)
```

## Utilisation

### Mode interactif

```bash
python run.py
```

### Utilisation programmatique

```python
from langchain_core.messages import HumanMessage
from src.custom_agent.agent import agent_graph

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

# Afficher l'histoire finale
print(response["current_story"])
```

### Mode streaming

```python
async for event in agent_graph.astream(
    {"messages": [HumanMessage(content="Write a story about: A brave kitten")]},
    config={"configurable": {"thread_id": "session001"}},
    stream_mode="values"
):
    if "current_story" in event:
        print(f"Story: {event['current_story']}")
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

Ce template montre comment créer un agent avec une logique conditionnelle complexe :

- **Conditions multiples** : Boucles conditionnelles, régénération conditionnelle
- **États persistants** : Stockage des résultats intermédiaires
- **Workflow personnalisé** : Orchestration avancée des sous-agents

Modifiez `src/custom_agent/agent.py` pour adapter la logique à vos besoins.

## Cas d'usage

- Génération de contenu avec validation multi-étapes
- Workflows conditionnels complexes
- Systèmes avec logique métier personnalisée



