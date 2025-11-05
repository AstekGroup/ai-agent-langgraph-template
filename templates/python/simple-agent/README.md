# Simple Agent Template

Agent LangGraph simple avec un outil de météo.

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
from src.simple_agent.agent import agent_graph

# Configuration de la session
config = {
    "configurable": {
        "thread_id": "session001"
    }
}

# Créer un message
message = HumanMessage(content="What's the weather in Paris?")

# Exécuter l'agent
response = agent_graph.invoke(
    {"messages": [message]},
    config=config
)

# Afficher la réponse
print(response["messages"][-1].content)
```

### Mode streaming

```python
async for event in agent_graph.astream(
    {"messages": [HumanMessage(content="What's the weather in Paris?")]},
    config={"configurable": {"thread_id": "session001"}},
    stream_mode="values"
):
    if "messages" in event:
        last_message = event["messages"][-1]
        if hasattr(last_message, "content"):
            print(last_message.content)
```

## Architecture

```
User → Agent Node → [Tools Node] → Agent Node → Response
```

Le graphe LangGraph utilise :
- **StateGraph** : Gestion de l'état de conversation
- **ToolNode** : Exécution des outils
- **MemorySaver** : Persistance de la conversation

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

### Ajouter un nouvel outil

1. Ajoutez la fonction dans `src/simple_agent/tools.py`
2. Décorez-la avec `@tool`
3. Ajoutez-la à la liste `tools` dans le même fichier

### Changer le modèle LLM

Modifiez les variables d'environnement dans `.env` :
- `LLM_PROVIDER` : `openai` ou `anthropic`
- `LLM_MODEL` : Nom du modèle (ex: `gpt-4o-mini`, `claude-3-5-sonnet-20241022`)



