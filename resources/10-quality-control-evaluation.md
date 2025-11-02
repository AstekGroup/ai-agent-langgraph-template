# Contrôle Qualité et Évaluation - LangChain et LangGraph

**Date de mise à jour : Novembre 2025**

## Tests

### Tests Unitaires

```python
import pytest
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph

def test_prompt_template():
    """Test de création de prompt template."""
    prompt = ChatPromptTemplate.from_template("Hello {name}")
    result = prompt.format(name="World")
    assert result == "Hello World"

def test_node_function():
    """Test d'une fonction de nœud."""
    state = {"messages": [("user", "test")]}
    result = node_function(state)
    assert "messages" in result
    assert len(result["messages"]) > 0

def test_state_transition():
    """Test de transition d'état."""
    state = {"messages": []}
    updated = add_message(state, "Hello")
    assert len(updated["messages"]) == 1
```

### Tests d'Intégration

```python
def test_full_chain():
    """Test d'une chaîne complète."""
    chain = prompt | model | parser
    result = chain.invoke({"topic": "AI"})
    assert isinstance(result, str)
    assert len(result) > 0

def test_graph_execution():
    """Test d'exécution d'un graph."""
    config = {"configurable": {"thread_id": "test-1"}}
    result = graph.invoke({"messages": [("user", "Hello")]}, config)
    assert "messages" in result
    assert len(result["messages"]) > 0

def test_memory_persistence():
    """Test de persistance de la mémoire."""
    config = {"configurable": {"thread_id": "test-2"}}
    
    # Premier appel
    result1 = graph.invoke({"messages": [("user", "My name is Alice")]}, config)
    
    # Deuxième appel - devrait se souvenir
    result2 = graph.invoke({"messages": [("user", "What's my name?")]}, config)
    
    assert "Alice" in result2["messages"][-1].content
```

### Tests de Performance

```python
import time

def test_response_time():
    """Test du temps de réponse."""
    start = time.time()
    result = chain.invoke({"topic": "test"})
    elapsed = time.time() - start
    
    assert elapsed < 5.0  # Doit répondre en moins de 5 secondes
    assert result is not None

def test_batch_performance():
    """Test de performance en batch."""
    inputs = [{"topic": f"topic_{i}"} for i in range(10)]
    
    start = time.time()
    results = chain.batch(inputs)
    elapsed = time.time() - start
    
    assert len(results) == 10
    assert elapsed < 30.0  # 10 requêtes en moins de 30 secondes
```

## Évaluation

### Évaluation avec LangSmith

```python
from langsmith import Client
from langchain.smith import RunEvaluator

client = Client()

def evaluate_chain(chain, test_dataset):
    """Évalue une chaîne avec un dataset de test."""
    results = client.evaluate(
        chain,
        data=test_dataset,
        evaluators=[
            RunEvaluator("answer_correctness"),
            RunEvaluator("answer_relevance"),
        ],
        experiment_name="chain_evaluation"
    )
    return results
```

### Métriques d'Évaluation

```python
def evaluate_response_quality(response: str, expected: str) -> dict:
    """Évalue la qualité d'une réponse."""
    metrics = {
        "length": len(response),
        "contains_keywords": check_keywords(response, expected),
        "semantic_similarity": compute_similarity(response, expected),
        "factual_accuracy": check_facts(response, expected)
    }
    return metrics

def evaluate_graph_performance(graph, test_cases: list) -> dict:
    """Évalue les performances d'un graph."""
    results = []
    for test_case in test_cases:
        start = time.time()
        result = graph.invoke(test_case["input"])
        elapsed = time.time() - start
        
        results.append({
            "test_case": test_case["id"],
            "execution_time": elapsed,
            "success": test_case["expected"] in str(result),
            "node_count": count_nodes_executed(graph, test_case)
        })
    
    return {
        "average_time": sum(r["execution_time"] for r in results) / len(results),
        "success_rate": sum(r["success"] for r in results) / len(results),
        "results": results
    }
```

## Validation

### Validation d'État

```python
from pydantic import BaseModel, validator

class StateValidator(BaseModel):
    """Valide l'état d'un graph."""
    messages: list
    user_id: str
    
    @validator('messages')
    def validate_messages(cls, v):
        if not v:
            raise ValueError("Messages cannot be empty")
        return v
    
    @validator('user_id')
    def validate_user_id(cls, v):
        if not v or len(v) < 1:
            raise ValueError("User ID must be non-empty")
        return v

def validate_state(state: dict) -> bool:
    """Valide un état avant traitement."""
    try:
        StateValidator(**state)
        return True
    except Exception as e:
        logger.error(f"State validation failed: {e}")
        return False
```

### Validation de Sortie

```python
def validate_output(output: dict, schema: dict) -> bool:
    """Valide la sortie selon un schéma."""
    required_keys = schema.get("required", [])
    
    for key in required_keys:
        if key not in output:
            return False
    
    # Validation de type
    for key, expected_type in schema.get("types", {}).items():
        if key in output and not isinstance(output[key], expected_type):
            return False
    
    return True
```

## Monitoring

### Logging

```python
import logging

logger = logging.getLogger(__name__)

def monitored_node(state: State) -> dict:
    """Node avec monitoring."""
    logger.info(f"Processing state: {state}")
    
    try:
        result = process(state)
        logger.info(f"Success: {result}")
        return result
    except Exception as e:
        logger.error(f"Error: {e}", exc_info=True)
        raise
```

### Métriques

```python
from prometheus_client import Counter, Histogram

# Métriques Prometheus
requests_total = Counter('requests_total', 'Total requests')
request_duration = Histogram('request_duration_seconds', 'Request duration')

def monitored_invoke(graph, input_data, config):
    """Invoke avec métriques."""
    requests_total.inc()
    
    with request_duration.time():
        result = graph.invoke(input_data, config)
    
    return result
```

### Observabilité avec LangSmith

```python
import os

# Configuration LangSmith
os.environ["LANGSMITH_TRACING"] = "true"
os.environ["LANGSMITH_API_KEY"] = "your-api-key"
os.environ["LANGSMITH_PROJECT"] = "production"

# Le traçage est automatique
graph.invoke(input)
```

## Gestion d'Erreurs

### Retry et Fallbacks

```python
from langchain_core.runnables import RunnableWithFallbacks

def create_resilient_chain():
    """Crée une chaîne résiliente avec fallbacks."""
    primary = ChatOpenAI(model="gpt-4")
    fallback = ChatAnthropic(model="claude-3-5-sonnet")
    
    chain = (
        prompt
        | primary.with_fallbacks([fallback])
        | StrOutputParser()
    )
    
    return chain

def create_retry_chain():
    """Crée une chaîne avec retry."""
    model = ChatOpenAI(model="gpt-4")
    
    chain = (
        prompt
        | model.with_retry(
            retry_if_exception_type=(TimeoutError,),
            wait_exponential_jitter=True,
            stop_after_attempt=3
        )
        | StrOutputParser()
    )
    
    return chain
```

### Gestion d'Erreurs dans les Nodes

```python
def robust_node(state: State) -> dict:
    """Node avec gestion d'erreurs robuste."""
    try:
        result = risky_operation(state)
        return {"result": result, "status": "success"}
    except TimeoutError:
        logger.warning("Timeout in node, retrying...")
        return {"status": "retry"}
    except Exception as e:
        logger.error(f"Error in node: {e}")
        return {
            "error": str(e),
            "status": "failed",
            "fallback": True
        }
```

## Qualité du Code

### Linting

```bash
# Ruff (recommandé)
ruff check .
ruff format .

# Pylint
pylint src/

# mypy (type checking)
mypy src/
```

### Formatage

```bash
# Black
black src/

# Ruff format
ruff format .
```

### Pre-commit Hooks

```yaml
# .pre-commit-config.yaml
repos:
  - repo: https://github.com/psf/black
    rev: 23.3.0
    hooks:
      - id: black
  - repo: https://github.com/charliermarsh/ruff-pre-commit
    rev: v0.0.254
    hooks:
      - id: ruff
```

## Benchmarking

### Performance Benchmarks

```python
import time
import statistics

def benchmark_chain(chain, test_cases: list, iterations: int = 10):
    """Benchmark une chaîne."""
    times = []
    
    for _ in range(iterations):
        for test_case in test_cases:
            start = time.time()
            chain.invoke(test_case)
            elapsed = time.time() - start
            times.append(elapsed)
    
    return {
        "mean": statistics.mean(times),
        "median": statistics.median(times),
        "stdev": statistics.stdev(times),
        "min": min(times),
        "max": max(times)
    }
```

### Load Testing

```python
import asyncio

async def load_test(graph, concurrent_users: int = 10):
    """Test de charge."""
    async def user_simulation():
        result = await graph.ainvoke({"messages": [("user", "test")]})
        return result
    
    tasks = [user_simulation() for _ in range(concurrent_users)]
    results = await asyncio.gather(*tasks)
    
    return {
        "total_requests": len(results),
        "successful": sum(1 for r in results if r),
        "failed": sum(1 for r in results if not r)
    }
```

## Documentation

### Docstrings

```python
def documented_node(state: State) -> dict:
    """
    Traite l'état et retourne les mises à jour.
    
    Cette fonction effectue le traitement principal du nœud.
    
    Args:
        state: État actuel du graph contenant les messages et métadonnées.
        
    Returns:
        dict: Dictionnaire contenant les mises à jour à appliquer à l'état.
            Doit contenir au moins une clé correspondant à State.
        
    Raises:
        ValueError: Si l'état est invalide ou incomplet.
        TimeoutError: Si le traitement dépasse le timeout.
        
    Example:
        >>> state = {"messages": [("user", "Hello")]}
        >>> result = documented_node(state)
        >>> "messages" in result
        True
    """
    pass
```

### Type Hints

```python
from typing import Dict, List, Optional

def typed_function(
    state: Dict[str, List[str]],
    config: Optional[Dict] = None
) -> Dict[str, List[str]]:
    """Fonction avec type hints complets."""
    pass
```

## Checklist Qualité

### Avant Production

- [ ] Tests unitaires passent (>80% coverage)
- [ ] Tests d'intégration passent
- [ ] Validation des entrées implémentée
- [ ] Gestion d'erreurs robuste
- [ ] Logging et monitoring configurés
- [ ] Documentation complète
- [ ] Type hints partout
- [ ] Linting et formatage OK
- [ ] Performance acceptable
- [ ] Sécurité vérifiée

## Ressources

- [LangSmith Evaluation](https://docs.smith.langchain.com/)
- [Testing Best Practices](https://python.langchain.com/docs/development/testing/)
- [Code Quality Guidelines](https://github.com/langchain-ai/langchain/blob/master/AGENTS.md)

