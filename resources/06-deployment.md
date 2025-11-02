# Déploiement - LangChain et LangGraph

**Date de mise à jour : Novembre 2025**

## Déploiement Local

### Développement avec Docker

```dockerfile
FROM python:3.11-slim

WORKDIR /app

# Installer les dépendances
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copier le code
COPY . .

# Commande par défaut
CMD ["python", "main.py"]
```

### Docker Compose

```yaml
version: '3.8'

services:
  langgraph-app:
    build: .
    ports:
      - "8000:8000"
    environment:
      - OPENAI_API_KEY=${OPENAI_API_KEY}
      - DATABASE_URL=${DATABASE_URL}
    volumes:
      - ./checkpoints:/app/checkpoints
```

## Déploiement Production

### LangServe (API REST)

```python
from langserve import add_routes
from fastapi import FastAPI

app = FastAPI()

# Ajouter votre chaîne/agent
add_routes(app, chain, path="/chain")

# Démarrer
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
```

### LangGraph Cloud

```bash
# Installation
pip install langgraph-cli

# Connexion
langgraph login

# Déployer
langgraph deploy
```

### Configuration pour Production

```python
# checkpointer pour production
from langgraph.checkpoint.postgres import PostgresSaver

checkpointer = PostgresSaver.from_conn_string(DATABASE_URL)
graph = builder.compile(checkpointer=checkpointer)

# Configuration avec variables d'environnement
import os

config = {
    "configurable": {
        "thread_id": os.getenv("THREAD_ID"),
        "user_id": os.getenv("USER_ID")
    }
}
```

## Gestion de l'État

### PostgreSQL

```python
from langgraph.checkpoint.postgres import PostgresSaver

DB_URI = "postgresql://user:pass@host/db"

# Setup (première fois)
checkpointer = PostgresSaver.from_conn_string(DB_URI)
checkpointer.setup()  # Créer les tables nécessaires

# Utilisation
graph = builder.compile(checkpointer=checkpointer)
```

### Redis

```python
from langgraph.checkpoint.redis import RedisSaver

REDIS_URL = "redis://localhost:6379"
checkpointer = RedisSaver.from_conn_string(REDIS_URL)
graph = builder.compile(checkpointer=checkpointer)
```

## Monitoring et Observabilité

### LangSmith

```python
import os

os.environ["LANGSMITH_TRACING"] = "true"
os.environ["LANGSMITH_API_KEY"] = "your-api-key"
os.environ["LANGSMITH_PROJECT"] = "production"

# Le traçage est automatique
graph.invoke(input)
```

### Métriques Custom

```python
from langchain_core.callbacks import BaseCallbackHandler

class MetricsCallback(BaseCallbackHandler):
    def on_chain_start(self, serialized, inputs, **kwargs):
        # Enregistrer métriques
        pass
    
    def on_chain_end(self, outputs, **kwargs):
        # Enregistrer métriques
        pass
```

## Sécurité

### Variables d'Environnement

```bash
# Utiliser des secrets managers
# AWS Secrets Manager, Azure Key Vault, etc.
export OPENAI_API_KEY=$(aws secretsmanager get-secret-value ...)
```

### Validation des Entrées

```python
from pydantic import BaseModel, validator

class Input(BaseModel):
    question: str
    
    @validator('question')
    def validate_question(cls, v):
        if len(v) > 1000:
            raise ValueError("Question too long")
        return v
```

### Rate Limiting

```python
from slowapi import Limiter
from slowapi.util import get_remote_address

limiter = Limiter(key_func=get_remote_address)

@app.post("/invoke")
@limiter.limit("10/minute")
def invoke_endpoint(request: Request):
    return graph.invoke(input)
```

## Scaling

### Horizontal Scaling

- Utiliser un load balancer
- Partager le checkpointer (PostgreSQL/Redis)
- Stateless nodes (pas d'état local)

### Vertical Scaling

- Optimiser les prompts
- Utiliser le batch processing
- Mettre en cache les réponses

## Tests

### Tests Unitaires

```python
import pytest
from langgraph.graph import StateGraph

def test_node():
    state = {"messages": [("user", "test")]}
    result = node_function(state)
    assert "messages" in result

def test_graph():
    graph = builder.compile()
    result = graph.invoke({"messages": [("user", "test")]})
    assert result["messages"]
```

### Tests d'Intégration

```python
def test_full_workflow():
    config = {"configurable": {"thread_id": "test-1"}}
    result1 = graph.invoke({"messages": [("user", "Hello")]}, config)
    result2 = graph.invoke({"messages": [("user", "Continue")]}, config)
    assert len(result2["messages"]) > len(result1["messages"])
```

## CI/CD

### GitHub Actions

```yaml
name: Deploy

on:
  push:
    branches: [main]

jobs:
  deploy:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v2
      - name: Deploy
        run: |
          pip install -r requirements.txt
          python deploy.py
```

## Ressources

- [LangServe Documentation](https://python.langchain.com/docs/langserve)
- [LangGraph Cloud](https://langchain-ai.github.io/langgraph/cloud/)
- [Docker Documentation](https://docs.docker.com/)

