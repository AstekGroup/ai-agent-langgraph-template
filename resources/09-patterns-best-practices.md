# Patterns et Best Practices - LangChain et LangGraph

**Date de mise à jour : Novembre 2025**

## Best Practices LangChain

### 1. Structure de Code

```python
# ✅ Bon: Séparation des responsabilités
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser

def create_chain():
    """Crée et retourne une chaîne configurée."""
    model = ChatOpenAI(model="gpt-4", temperature=0.7)
    prompt = ChatPromptTemplate.from_template("Tell me about {topic}")
    return prompt | model | StrOutputParser()

# ❌ Mauvais: Tout mélangé
def bad_example():
    return ChatPromptTemplate.from_template("...") | ChatOpenAI() | StrOutputParser()
```

### 2. Gestion des Erreurs

```python
# ✅ Bon: Fallbacks et retries
from langchain_core.runnables import RunnableWithFallbacks

primary_model = ChatOpenAI(model="gpt-4")
fallback_model = ChatAnthropic(model="claude-3-5-sonnet")

chain = (
    prompt
    | primary_model.with_fallbacks([fallback_model])
    | StrOutputParser()
)

# ✅ Bon: Retry avec backoff exponentiel
chain_with_retry = (
    prompt
    | primary_model.with_retry(
        retry_if_exception_type=(TimeoutError,),
        wait_exponential_jitter=True,
        stop_after_attempt=3
    )
    | StrOutputParser()
)
```

### 3. Validation des Entrées

```python
# ✅ Bon: Validation avec Pydantic
from pydantic import BaseModel, Field, validator

class Input(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    
    @validator('question')
    def validate_question(cls, v):
        # Validation personnalisée
        if not v.strip():
            raise ValueError("Question cannot be empty")
        return v.strip()

# Utilisation
input_data = Input(question="What is AI?")
chain.invoke(input_data.model_dump())
```

### 4. Gestion de la Mémoire

```python
# ✅ Bon: Mémoire avec limite de tokens
from langchain_core.messages import trim_messages
from langchain_core.prompts import MessagesPlaceholder

def trim_history(messages, max_tokens=2000):
    """Tronque l'historique pour respecter la limite de tokens."""
    return trim_messages(
        messages,
        max_tokens=max_tokens,
        strategy="last",
        start_on="human",
        end_on=["human", "ai"]
    )

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}")
])
```

### 5. Performance

```python
# ✅ Bon: Batch processing pour plusieurs requêtes
results = chain.batch([
    {"topic": "AI"},
    {"topic": "Machine Learning"},
    {"topic": "Deep Learning"}
])

# ✅ Bon: Exécution parallèle
parallel_chain = {
    "summary": summary_chain,
    "sentiment": sentiment_chain,
    "keywords": keywords_chain
}
results = parallel_chain.invoke({"text": text})
```

## Best Practices LangGraph

### 1. Structure de l'État

```python
# ✅ Bon: État bien typé avec réducteurs explicites
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages

class State(TypedDict):
    messages: Annotated[list, add_messages]  # Réducteur explicite
    user_id: str
    context: dict

# ❌ Mauvais: État non typé
# state = {"messages": [], "user_id": ""}  # Pas de type safety
```

### 2. Nodes Idempotents

```python
# ✅ Bon: Node idempotent (peut être réexécuté sans effet de bord)
def process_node(state: State) -> dict:
    """Traite l'état sans effet de bord."""
    # Pas de modification directe de l'état
    result = compute_result(state["messages"])
    return {"result": result}  # Retourne seulement les mises à jour

# ❌ Mauvais: Node avec effets de bord
# def bad_node(state: State):
#     state["result"] = compute_result()  # Modification directe
#     return {}
```

### 3. Gestion des Erreurs dans les Nodes

```python
# ✅ Bon: Gestion d'erreurs avec fallback
def robust_node(state: State) -> dict:
    """Node avec gestion d'erreurs robuste."""
    try:
        result = risky_operation(state)
        return {"result": result}
    except Exception as e:
        # Log l'erreur et retourne un état sécurisé
        logger.error(f"Error in node: {e}")
        return {"error": str(e), "status": "failed"}
```

### 4. Checkpointing

```python
# ✅ Bon: Checkpointing pour production
from langgraph.checkpoint.postgres import PostgresSaver

# Développement
checkpointer = InMemorySaver()

# Production
checkpointer = PostgresSaver.from_conn_string(DATABASE_URL)
checkpointer.setup()  # Créer les tables

graph = builder.compile(checkpointer=checkpointer)

# ✅ Bon: Utiliser thread_id pour isolation
config = {"configurable": {"thread_id": f"user_{user_id}"}}
graph.invoke(input, config)
```

### 5. Conditional Edges

```python
# ✅ Bon: Fonction de routage claire et testable
def should_continue(state: State) -> str:
    """Détermine le prochain nœud basé sur l'état."""
    messages = state["messages"]
    last_message = messages[-1]
    
    # Logique claire et testable
    if last_message.tool_calls:
        return "tools"
    elif needs_human_input(state):
        return "human_review"
    else:
        return END

# ❌ Mauvais: Logique complexe dans le routage
# def bad_routing(state: State):
#     # Trop de logique ici
#     return "complex_route"
```

### 6. Human-in-the-Loop

```python
# ✅ Bon: Human-in-the-loop avec timeout
from langgraph.graph import interrupt

def human_review_node(state: State):
    """Interrompt pour approbation humaine avec timeout."""
    try:
        interrupt("Waiting for human approval", timeout=300)
        return {"approved": True}
    except TimeoutError:
        # Fallback si pas de réponse
        return {"approved": False, "status": "timeout"}
```

### 7. Streaming

```python
# ✅ Bon: Streaming pour meilleure UX
async def stream_graph(input_data):
    """Stream les résultats pour une meilleure expérience utilisateur."""
    async for chunk in graph.astream(
        input_data,
        config=config,
        stream_mode="values"
    ):
        yield chunk["messages"][-1].content
```

## Patterns Réutilisables

### Pattern: Agent avec Mémoire

```python
from langgraph.checkpoint.memory import InMemorySaver

def create_agent_with_memory(model, tools):
    """Crée un agent avec mémoire persistante."""
    checkpointer = InMemorySaver()
    
    def agent_node(state: MessagesState):
        llm_with_tools = model.bind_tools(tools)
        response = llm_with_tools.invoke(state["messages"])
        return {"messages": [response]}
    
    builder = StateGraph(MessagesState)
    builder.add_node("agent", agent_node)
    builder.add_edge(START, "agent")
    
    return builder.compile(checkpointer=checkpointer)
```

### Pattern: RAG avec Réévaluation

```python
def create_rag_graph(retriever, model):
    """Crée un graph RAG avec réévaluation."""
    
    def retrieve(state: GraphState):
        docs = retriever.invoke(state["question"])
        return {"documents": docs}
    
    def generate(state: GraphState):
        # Génération avec contexte
        pass
    
    def grade(state: GraphState):
        # Évaluer si la réponse est suffisante
        if needs_more_context(state):
            return "retrieve"
        return "end"
    
    builder = StateGraph(GraphState)
    builder.add_node("retrieve", retrieve)
    builder.add_node("generate", generate)
    builder.add_conditional_edges("generate", grade)
    return builder.compile()
```

### Pattern: Supervisor Multi-Agents

```python
def create_supervisor_graph(agents: dict):
    """Crée un système multi-agents avec superviseur."""
    
    def supervisor(state: MessagesState) -> Command:
        # Logique de routage
        next_agent = determine_next_agent(state)
        return Command(goto=next_agent)
    
    builder = StateGraph(MessagesState)
    builder.add_node("supervisor", supervisor)
    
    for name, agent in agents.items():
        builder.add_node(name, agent)
    
    builder.add_edge(START, "supervisor")
    builder.add_conditional_edges("supervisor", route_to_agent)
    
    return builder.compile()
```

## Sécurité

### 1. Validation des Entrées

```python
# ✅ Toujours valider les entrées utilisateur
def sanitize_input(user_input: str) -> str:
    """Sanitize et valide l'entrée utilisateur."""
    # Enlever les caractères dangereux
    cleaned = user_input.strip()[:1000]  # Limiter la longueur
    # Validation supplémentaire
    if not cleaned:
        raise ValueError("Input cannot be empty")
    return cleaned
```

### 2. Gestion des Secrets

```python
# ✅ Utiliser des variables d'environnement
import os
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")

# ❌ Jamais hardcoder les secrets
# api_key = "sk-..."  # ❌
```

### 3. Rate Limiting

```python
# ✅ Implémenter rate limiting
from slowapi import Limiter

limiter = Limiter(key_func=get_remote_address)

@app.post("/invoke")
@limiter.limit("10/minute")
def invoke_endpoint(request: Request):
    return graph.invoke(input)
```

## Performance

### 1. Caching

```python
# ✅ Mettre en cache les résultats coûteux
from langchain.cache import InMemoryCache
from langchain.globals import set_llm_cache

set_llm_cache(InMemoryCache())
```

### 2. Batch Processing

```python
# ✅ Utiliser batch pour plusieurs requêtes
results = chain.batch(inputs, config={"max_concurrency": 5})
```

### 3. Streaming

```python
# ✅ Streaming pour meilleure UX
async for chunk in chain.astream(input):
    yield chunk
```

## Tests

### 1. Tests Unitaires

```python
# ✅ Tester chaque composant indépendamment
def test_prompt():
    prompt = ChatPromptTemplate.from_template("Hello {name}")
    assert prompt.format(name="World") == "Hello World"

def test_node():
    state = {"messages": [("user", "test")]}
    result = node_function(state)
    assert "messages" in result
```

### 2. Tests d'Intégration

```python
# ✅ Tester le workflow complet
def test_graph_workflow():
    config = {"configurable": {"thread_id": "test"}}
    result = graph.invoke({"messages": [("user", "test")]}, config)
    assert result["messages"]
```

## Documentation

### 1. Docstrings

```python
# ✅ Documentation complète
def process_node(state: State) -> dict:
    """
    Traite l'état et retourne les mises à jour.
    
    Args:
        state: État actuel du graph
        
    Returns:
        dict: Mises à jour à appliquer à l'état
        
    Raises:
        ValueError: Si l'état est invalide
    """
    pass
```

### 2. Types

```python
# ✅ Toujours utiliser les type hints
from typing import Dict, List

def process(state: State) -> Dict[str, List[str]]:
    """Fonction avec types explicites."""
    pass
```

## Ressources

- [LangChain Best Practices](https://python.langchain.com/docs/guides/)
- [LangGraph Patterns](https://langchain-ai.github.io/langgraph/tutorials/)
- [Code Quality Guidelines](https://github.com/langchain-ai/langchain/blob/master/AGENTS.md)

