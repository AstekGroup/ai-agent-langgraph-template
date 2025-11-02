# Architecture - LangChain et LangGraph

**Date de mise à jour : Novembre 2025**

## Architecture LangChain

### Composants principaux

#### 1. LangChain Expression Language (LCEL)

LCEL est un langage déclaratif pour composer des workflows. Il utilise l'opérateur `|` pour chaîner les composants :

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser

chain = (
    ChatPromptTemplate.from_template("Tell me about {topic}")
    | ChatOpenAI(model="gpt-4")
    | StrOutputParser()
)
```

#### 2. Runnables

Tous les composants LangChain sont des `Runnable` qui implémentent une interface commune :

- `invoke()` : Exécution synchrone
- `ainvoke()` : Exécution asynchrone
- `stream()` : Streaming synchrone
- `astream()` : Streaming asynchrone
- `batch()` : Traitement par lots

#### 3. Messages

LangChain utilise un système de messages standardisé :

- `HumanMessage` : Message de l'utilisateur
- `AIMessage` : Réponse du modèle
- `SystemMessage` : Instructions système
- `ToolMessage` : Résultats d'appels d'outils

#### 4. État et Mémoire

- **Memory** : Stockage de l'historique conversationnel
- **State** : Gestion de l'état dans les chaînes complexes
- **Checkpoints** : Points de sauvegarde pour la reprise

### Architecture modulaire

```
┌─────────────────────────────────────────────────┐
│              Application Layer                  │
│  (Agents, Chains, RAG, Custom Workflows)       │
└─────────────────────────────────────────────────┘
                    │
┌─────────────────────────────────────────────────┐
│            LangChain Expression Language         │
│  (LCEL - Composition déclarative)              │
└─────────────────────────────────────────────────┘
                    │
┌─────────────────────────────────────────────────┐
│            Core Components                      │
│  - Models (LLM, Chat, Embeddings)               │
│  - Prompts (Templates, Few-shot)                │
│  - Tools (Functions, APIs, Databases)           │
│  - Memory (Conversation, State)                  │
│  - Output Parsers (Structured, JSON)            │
└─────────────────────────────────────────────────┘
                    │
┌─────────────────────────────────────────────────┐
│            Integrations Layer                   │
│  (700+ intégrations)                           │
└─────────────────────────────────────────────────┘
```

## Architecture LangGraph

### Composants principaux

#### 1. StateGraph

Le composant central de LangGraph est `StateGraph`, qui définit la structure d'un workflow avec état :

```python
from langgraph.graph import StateGraph, MessagesState, START, END

builder = StateGraph(MessagesState)
builder.add_node("agent", agent_node)
builder.add_edge(START, "agent")
builder.add_edge("agent", END)
graph = builder.compile()
```

#### 2. État (State)

L'état est défini comme un `TypedDict` en Python ou un schéma Zod en TypeScript :

```python
from typing_extensions import TypedDict
from typing import Annotated
from langgraph.graph.message import add_messages

class State(TypedDict):
    messages: Annotated[list, add_messages]
    user_id: str
    context: dict
```

#### 3. Nœuds (Nodes)

Les nœuds sont des fonctions qui transforment l'état :

```python
def agent_node(state: State) -> State:
    # Traitement basé sur l'état
    response = model.invoke(state["messages"])
    return {"messages": [response]}
```

#### 4. Arêtes (Edges)

Les arêtes définissent le flux d'exécution :

- **Arêtes simples** : Transitions fixes entre nœuds
- **Arêtes conditionnelles** : Routage dynamique basé sur l'état

```python
def should_continue(state: State) -> str:
    if state["messages"][-1].tool_calls:
        return "tools"
    return END

builder.add_conditional_edges("agent", should_continue)
```

#### 5. Checkpointing

Système de sauvegarde d'état pour la persistance :

- **InMemorySaver** : Stockage en mémoire (dev)
- **PostgresSaver** : Stockage PostgreSQL (production)
- **RedisSaver** : Stockage Redis (production)

### Architecture en graphe

```
┌─────────────────────────────────────────────────┐
│              LangGraph Runtime                   │
│  (Orchestration, State Management, Persistence) │
└─────────────────────────────────────────────────┘
                    │
┌─────────────────────────────────────────────────┐
│              StateGraph                         │
│  ┌──────────┐      ┌──────────┐                │
│  │  START   │─────▶│  Node 1  │                │
│  └──────────┘      └──────────┘                │
│                           │                      │
│                    ┌──────▼──────┐              │
│                    │ Conditional │              │
│                    │    Edge     │              │
│                    └──────┬──────┘              │
│          ┌─────────────────┼─────────────────┐  │
│          │                 │                 │  │
│    ┌─────▼─────┐    ┌─────▼─────┐    ┌─────▼──┐│
│    │  Node 2   │    │  Node 3   │    │  END   ││
│    └───────────┘    └───────────┘    └────────┘│
└─────────────────────────────────────────────────┘
                    │
┌─────────────────────────────────────────────────┐
│            Checkpointer & Store                 │
│  (Postgres, Redis, Memory)                      │
└─────────────────────────────────────────────────┘
```

## Patterns d'architecture

### 1. Agent simple avec outils

```python
from langgraph.prebuilt import create_react_agent

agent = create_react_agent(model, tools)
```

### 2. Agent avec réflexion

```python
builder = StateGraph(State)
builder.add_node("generate", generation_node)
builder.add_node("reflect", reflection_node)
builder.add_conditional_edges("generate", should_continue)
```

### 3. Système multi-agents

```python
builder = StateGraph(MessagesState)
builder.add_node("supervisor", supervisor_node)
builder.add_node("agent_1", agent_1_node)
builder.add_node("agent_2", agent_2_node)
builder.add_conditional_edges("supervisor", route_to_agent)
```

### 4. RAG avec LangGraph

```python
builder = StateGraph(GraphState)
builder.add_node("retrieve", retrieve_node)
builder.add_node("generate", generate_node)
builder.add_node("grade", grade_node)
builder.add_conditional_edges("grade", route_decision)
```

## Gestion de l'état

### Types de réduction

- **add_messages** : Ajoute des messages à une liste
- **operator.add** : Addition pour les listes
- **operator.setitem** : Remplacement de valeurs

### Persistance

```python
from langgraph.checkpoint.postgres import PostgresSaver

checkpointer = PostgresSaver.from_conn_string(DB_URI)
graph = builder.compile(checkpointer=checkpointer)

config = {"configurable": {"thread_id": "1"}}
graph.invoke(input, config)
```

## Streaming

LangGraph supporte plusieurs modes de streaming :

- **"values"** : État complet à chaque étape
- **"updates"** : Seulement les changements
- **"messages"** : Messages uniquement

```python
for chunk in graph.stream(input, stream_mode="values"):
    print(chunk)
```

## Intégrations

### LangChain

- Utilise les composants LangChain (modèles, prompts, outils)
- Compatible avec toutes les intégrations LangChain

### LangSmith

- Observabilité et traçage
- Évaluation et débogage
- Monitoring de production

### Déploiement

- LangGraph Cloud : Déploiement managé
- LangServe : API REST pour les agents
- Docker : Containerisation

## Bonnes pratiques

1. **Séparation des responsabilités** : Un nœud = une responsabilité
2. **Gestion d'erreurs** : Utiliser des fallbacks et retries
3. **Validation** : Valider l'état à chaque étape
4. **Documentation** : Documenter chaque nœud et arête
5. **Tests** : Tester chaque nœud indépendamment

## Ressources

- [Documentation LangChain Architecture](https://python.langchain.com/docs/concepts/architecture/)
- [Documentation LangGraph Concepts](https://langchain-ai.github.io/langgraph/)
- [Exemples d'architecture](05-examples-patterns.md)

