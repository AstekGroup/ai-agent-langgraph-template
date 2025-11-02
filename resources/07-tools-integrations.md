# Intégrations d'Outils - LangChain et LangGraph

**Date de mise à jour : Novembre 2025**

## Outils Intégrés

### Outils de Recherche

```python
from langchain_community.tools import TavilySearchResults

search = TavilySearchResults(max_results=2)
tools = [search]

agent = create_react_agent(model, tools)
```

### Outils de Base de Données

```python
from langchain_community.tools import SQLDatabaseToolkit
from langchain_community.utilities import SQLDatabase

db = SQLDatabase.from_uri("postgresql://...")
toolkit = SQLDatabaseToolkit(db=db)
tools = toolkit.get_tools()
```

### Outils Web

```python
from langchain_community.tools import DuckDuckGoSearchRun

search = DuckDuckGoSearchRun()
tools = [search]
```

## Création d'Outils Personnalisés

### Outil Simple

```python
from langchain_core.tools import tool
from typing import Annotated

@tool
def calculator(expression: str) -> float:
    """Evaluate a mathematical expression."""
    return eval(expression)  # Attention: sécurité en production

@tool
def get_weather(
    location: Annotated[str, "City name"],
    units: str = "celsius"
) -> str:
    """Get current weather for a location."""
    # Appel API météo
    return f"Weather in {location}: 22°C"
```

### Outil avec Structuré

```python
from pydantic import BaseModel, Field

class WeatherInput(BaseModel):
    location: str = Field(description="City name")
    units: str = Field(default="celsius", description="Temperature units")

@tool(args_schema=WeatherInput)
def get_weather_tool(input: WeatherInput) -> str:
    """Get current weather."""
    return f"Weather in {input.location}: 22°{input.units[0].upper()}"
```

### Outil avec Async

```python
import asyncio

@tool
async def async_search(query: str) -> str:
    """Search asynchronously."""
    await asyncio.sleep(0.1)
    return f"Results for {query}"
```

## Intégrations Populaires

### Vector Stores

```python
# Chroma
from langchain_chroma import Chroma
vectorstore = Chroma.from_documents(documents, embedding)

# Pinecone
from langchain_pinecone import PineconeVectorStore
vectorstore = PineconeVectorStore.from_documents(documents, embedding)

# Weaviate
from langchain_weaviate import WeaviateVectorStore
vectorstore = WeaviateVectorStore.from_documents(documents, embedding)
```

### Document Loaders

```python
# PDF
from langchain_community.document_loaders import PyPDFLoader
loader = PyPDFLoader("document.pdf")
documents = loader.load()

# Web
from langchain_community.document_loaders import WebBaseLoader
loader = WebBaseLoader("https://example.com")
documents = loader.load()

# CSV
from langchain_community.document_loaders import CSVLoader
loader = CSVLoader("data.csv")
documents = loader.load()
```

### LLM Providers

```python
# OpenAI
from langchain_openai import ChatOpenAI
model = ChatOpenAI(model="gpt-4")

# Anthropic
from langchain_anthropic import ChatAnthropic
model = ChatAnthropic(model="claude-3-5-sonnet")

# Google
from langchain_google_genai import ChatGoogleGenerativeAI
model = ChatGoogleGenerativeAI(model="gemini-pro")

# Ollama (local)
from langchain_ollama import ChatOllama
model = ChatOllama(model="llama2")
```

## Intégration dans LangGraph

### ToolNode

```python
from langgraph.prebuilt import ToolNode

tools = [get_weather, calculator]
tool_node = ToolNode(tools)

builder = StateGraph(MessagesState)
builder.add_node("tools", tool_node)
```

### Agent avec Outils

```python
from langgraph.prebuilt import create_react_agent

tools = [get_weather, calculator]
agent = create_react_agent(model, tools)

# Ou intégrer dans un graph
builder = StateGraph(MessagesState)
builder.add_node("agent", agent)
```

## Patterns d'Intégration

### API REST

```python
import requests

@tool
def call_api(endpoint: str, method: str = "GET", data: dict = None) -> str:
    """Call a REST API endpoint."""
    if method == "GET":
        response = requests.get(endpoint)
    else:
        response = requests.post(endpoint, json=data)
    return response.text
```

### Base de Données

```python
import sqlite3

@tool
def query_database(query: str) -> str:
    """Query SQLite database."""
    conn = sqlite3.connect("database.db")
    cursor = conn.cursor()
    cursor.execute(query)
    results = cursor.fetchall()
    conn.close()
    return str(results)
```

### Fichiers

```python
@tool
def read_file(filepath: str) -> str:
    """Read a file."""
    with open(filepath, 'r') as f:
        return f.read()
```

## Gestion des Erreurs

```python
from langchain_core.tools import tool

@tool
def risky_tool(input: str) -> str:
    """Tool that might fail."""
    try:
        # Opération risquée
        result = perform_operation(input)
        return result
    except Exception as e:
        return f"Error: {str(e)}"
```

## Validation

```python
from pydantic import BaseModel, Field, validator

class ToolInput(BaseModel):
    email: str = Field(description="Email address")
    
    @validator('email')
    def validate_email(cls, v):
        if '@' not in v:
            raise ValueError("Invalid email")
        return v

@tool(args_schema=ToolInput)
def send_email(input: ToolInput) -> str:
    """Send an email."""
    return f"Email sent to {input.email}"
```

## Ressources

- [LangChain Integrations](https://python.langchain.com/docs/integrations/)
- [LangChain Tools](https://python.langchain.com/docs/modules/tools/)
- [Community Tools](https://github.com/langchain-ai/langchain-community)

