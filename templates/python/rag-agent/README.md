# RAG Agent Template

Agent LangGraph avec RAG (Retrieval-Augmented Generation) pour recherche contextuelle dans une base de documents.

## Architecture

```
User → Agent Node → [RAG Tool] → Agent Node → Response
```

Le processus :
1. L'utilisateur pose une question
2. L'agent utilise l'outil `retrieve_documentation` pour chercher dans le corpus
3. L'agent synthétise la réponse basée sur les documents récupérés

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

### Configuration RAG

Par défaut, le template utilise ChromaDB pour stocker les documents. Vous pouvez :
- Ajouter vos propres documents au vecteur store
- Utiliser un service externe (Pinecone, Weaviate, etc.)
- Modifier les paramètres de recherche dans `src/rag_agent/agent.py`

## Utilisation

### Mode interactif

```bash
python run.py
```

### Utilisation programmatique

```python
from langchain_core.messages import HumanMessage
from src.rag_agent.agent import agent_graph

# Configuration de la session
config = {
    "configurable": {
        "thread_id": "session001"
    }
}

# Créer un message
message = HumanMessage(content="What is LangGraph?")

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
    {"messages": [HumanMessage(content="What is LangGraph?")]},
    config={"configurable": {"thread_id": "session001"}},
    stream_mode="values"
):
    if "messages" in event:
        last_message = event["messages"][-1]
        if hasattr(last_message, "content"):
            print(last_message.content)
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

### Ajouter des documents

Modifiez la fonction `get_retriever()` dans `src/rag_agent/agent.py` pour charger vos propres documents.

### Changer le vecteur store

Modifiez les variables d'environnement et la logique dans `get_retriever()` pour utiliser un autre vecteur store (Pinecone, Weaviate, etc.).

## Cas d'usage

- Assistant de documentation
- Chatbot avec connaissances spécifiques
- Recherche dans une base de connaissances



