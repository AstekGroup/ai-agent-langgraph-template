# Guide de Démarrage Rapide - LangChain et LangGraph

**Date de mise à jour : Novembre 2025**

## Installation

### Prérequis

- Python 3.10 ou supérieur
- pip, Poetry, ou uv (recommandé)

### Installation LangChain

```bash
# Avec pip
pip install --upgrade langchain langchain-openai

# Avec uv (recommandé)
uv pip install langchain langchain-openai

# Avec Poetry
poetry add langchain langchain-openai
```

### Installation LangGraph

```bash
# Avec pip
pip install --upgrade langgraph

# Avec uv
uv pip install langgraph

# Avec Poetry
poetry add langgraph
```

### Configuration des variables d'environnement

Créez un fichier `.env` :

```bash
# OpenAI
OPENAI_API_KEY=your-api-key-here

# Anthropic (optionnel)
ANTHROPIC_API_KEY=your-api-key-here

# LangSmith (optionnel, pour l'observabilité)
LANGSMITH_API_KEY=your-api-key-here
LANGSMITH_TRACING=true
```

## Démarrage rapide avec LangChain

### 1. Chaîne simple

```python
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Initialiser le modèle
model = ChatOpenAI(model="gpt-4", temperature=0.7)

# Créer un prompt
prompt = ChatPromptTemplate.from_template("Tell me a joke about {topic}")

# Créer la chaîne
chain = prompt | model | StrOutputParser()

# Utiliser la chaîne
result = chain.invoke({"topic": "programmers"})
print(result)
```

### 2. Chaîne avec mémoire

```python
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}")
])

chain = prompt | model | StrOutputParser()

# Premier tour
chat_history = []
response1 = chain.invoke({
    "input": "My name is Alice",
    "chat_history": chat_history
})

# Ajouter à l'historique
chat_history.extend([
    HumanMessage(content="My name is Alice"),
    AIMessage(content=response1)
])

# Deuxième tour - le modèle se souvient
response2 = chain.invoke({
    "input": "What's my name?",
    "chat_history": chat_history
})
print(response2)  # "Your name is Alice"
```

### 3. Agent avec outils

```python
from langchain_core.tools import tool
from langchain.agents import create_agent

# Définir un outil
@tool
def get_weather(location: str) -> str:
    """Get the current weather for a location."""
    return f"Weather in {location}: 22°C, sunny"

# Créer un agent
agent = create_agent(
    model="openai:gpt-4",
    tools=[get_weather],
    system_prompt="You are a helpful assistant that can check the weather."
)

# Utiliser l'agent
result = agent.invoke({
    "messages": [("user", "What's the weather in Paris?")]
})
print(result["messages"][-1].content)
```

### 4. RAG (Retrieval-Augmented Generation)

```python
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.runnables import RunnablePassthrough
from operator import itemgetter

# Documents
documents = [
    "LangChain is a framework for developing LLM applications.",
    "It provides tools for prompt management, chains, and agents.",
    "LCEL (LangChain Expression Language) enables declarative composition."
]

# Séparer les documents
text_splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)
splits = text_splitter.create_documents(documents)

# Créer le vector store
vectorstore = Chroma.from_documents(
    documents=splits,
    embedding=OpenAIEmbeddings()
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

# Créer le prompt RAG
prompt = ChatPromptTemplate.from_template("""
Answer the question based only on the following context:

{context}

Question: {question}
""")

# Créer la chaîne RAG
rag_chain = (
    RunnablePassthrough.assign(
        context=itemgetter("question") | retriever | 
        (lambda docs: "\n\n".join(doc.page_content for doc in docs))
    )
    | prompt
    | model
    | StrOutputParser()
)

# Utiliser la chaîne RAG
answer = rag_chain.invoke({"question": "What is LCEL?"})
print(answer)
```

## Démarrage rapide avec LangGraph

### 1. Graph simple

```python
from langgraph.graph import StateGraph, MessagesState, START, END
from langchain_openai import ChatOpenAI

model = ChatOpenAI(model="gpt-4")

def call_model(state: MessagesState):
    response = model.invoke(state["messages"])
    return {"messages": [response]}

# Créer le graph
builder = StateGraph(MessagesState)
builder.add_node("agent", call_model)
builder.add_edge(START, "agent")
builder.add_edge("agent", END)
graph = builder.compile()

# Utiliser le graph
result = graph.invoke({"messages": [("user", "Hello!")]})
print(result["messages"][-1].content)
```

### 2. Graph avec mémoire

```python
from langgraph.checkpoint.memory import InMemorySaver

# Ajouter un checkpointer
checkpointer = InMemorySaver()
graph = builder.compile(checkpointer=checkpointer)

# Utiliser avec un thread_id pour la persistance
config = {"configurable": {"thread_id": "1"}}

# Premier message
graph.invoke(
    {"messages": [("user", "Hi, my name is Bob")]},
    config
)

# Deuxième message - le graph se souvient
result = graph.invoke(
    {"messages": [("user", "What's my name?")]},
    config
)
print(result["messages"][-1].content)  # "Your name is Bob"
```

### 3. Graph avec outils

```python
from langgraph.prebuilt import ToolNode

# Définir les outils
tools = [get_weather]
tool_node = ToolNode(tools)

# Modèle avec outils
llm_with_tools = model.bind_tools(tools)

def should_continue(state):
    messages = state["messages"]
    last_message = messages[-1]
    if last_message.tool_calls:
        return "tools"
    return END

# Créer le graph
builder = StateGraph(MessagesState)
builder.add_node("agent", lambda state: {"messages": [llm_with_tools.invoke(state["messages"])]})
builder.add_node("tools", tool_node)
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", should_continue)
builder.add_edge("tools", "agent")
graph = builder.compile()

# Utiliser
result = graph.invoke({"messages": [("user", "What's the weather in Paris?")]})
```

### 4. Graph avec état personnalisé

```python
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages

class State(TypedDict):
    messages: Annotated[list, add_messages]
    user_id: str
    context: dict

def agent_node(state: State):
    # Accéder à l'état personnalisé
    user_id = state["user_id"]
    context = state["context"]
    
    response = model.invoke(state["messages"])
    return {"messages": [response]}

builder = StateGraph(State)
builder.add_node("agent", agent_node)
builder.add_edge(START, "agent")
builder.add_edge("agent", END)
graph = builder.compile()

result = graph.invoke({
    "messages": [("user", "Hello")],
    "user_id": "123",
    "context": {}
})
```

### 5. Streaming

```python
# Streaming des valeurs
for chunk in graph.stream(
    {"messages": [("user", "Tell me a story")]},
    stream_mode="values"
):
    print(chunk["messages"][-1].content)

# Streaming des mises à jour
for chunk in graph.stream(
    {"messages": [("user", "Tell me a story")]},
    stream_mode="updates"
):
    print(chunk)
```

## Exemples avancés

### Agent avec réflexion

```python
from langgraph.graph import StateGraph
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages

class State(TypedDict):
    messages: Annotated[list, add_messages]

def generation_node(state: State):
    response = model.invoke(state["messages"])
    return {"messages": [response]}

def reflection_node(state: State):
    # Logique de réflexion
    reflection_prompt = ChatPromptTemplate.from_template("Review: {messages}")
    reflection = model.invoke(reflection_prompt.format_messages(
        messages=state["messages"][-1].content
    ))
    return {"messages": [reflection]}

def should_continue(state: State):
    if len(state["messages"]) > 6:
        return END
    return "reflect"

builder = StateGraph(State)
builder.add_node("generate", generation_node)
builder.add_node("reflect", reflection_node)
builder.add_edge(START, "generate")
builder.add_conditional_edges("generate", should_continue)
builder.add_edge("reflect", "generate")
graph = builder.compile()
```

### Système multi-agents

```python
from langgraph.types import Command
from typing import Literal

def supervisor(state: MessagesState) -> Command[Literal["agent_1", "agent_2", END]]:
    # Logique de routage
    response = model.invoke("Which agent should handle this?")
    return Command(goto=response.content)

def agent_1(state: MessagesState) -> Command[Literal["supervisor"]]:
    response = model.invoke(state["messages"])
    return Command(
        goto="supervisor",
        update={"messages": [response]}
    )

builder = StateGraph(MessagesState)
builder.add_node("supervisor", supervisor)
builder.add_node("agent_1", agent_1)
builder.add_edge(START, "supervisor")
supervisor_graph = builder.compile()
```

## Prochaines étapes

- [Référence API](04-api-reference.md)
- [Exemples et patterns](05-examples-patterns.md)
- [Déploiement](06-deployment.md)
- [Intégrations](07-tools-integrations.md)

