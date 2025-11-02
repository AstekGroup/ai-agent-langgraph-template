# Référence API - LangChain et LangGraph

**Date de mise à jour : Novembre 2025**

## LangChain API

### Core Components

#### Runnables

Tous les composants LangChain implémentent l'interface `Runnable` :

```python
from langchain_core.runnables import Runnable

# Méthodes communes
chain.invoke(input)           # Exécution synchrone
await chain.ainvoke(input)    # Exécution asynchrone
chain.stream(input)            # Streaming synchrone
await chain.astream(input)     # Streaming asynchrone
chain.batch([input1, input2])  # Traitement par lots
```

#### Models

```python
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic

# OpenAI
model = ChatOpenAI(
    model="gpt-4",
    temperature=0.7,
    max_tokens=1000
)

# Anthropic
model = ChatAnthropic(
    model="claude-3-5-sonnet-latest",
    temperature=0.7
)

# Méthodes
response = model.invoke(messages)
response = model.bind_tools(tools)
response = model.with_structured_output(PydanticModel)
```

#### Prompts

```python
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# Template simple
prompt = ChatPromptTemplate.from_template("Tell me about {topic}")

# Template avec historique
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}")
])

# Utilisation
formatted = prompt.format(topic="AI")
formatted = prompt.format_messages(topic="AI")
```

#### Output Parsers

```python
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from pydantic import BaseModel

# Parser simple
parser = StrOutputParser()

# Parser JSON avec validation
class Recipe(BaseModel):
    name: str
    ingredients: list[str]

parser = JsonOutputParser(pydantic_object=Recipe)
format_instructions = parser.get_format_instructions()
```

#### Tools

```python
from langchain_core.tools import tool
from typing import Annotated

@tool
def get_weather(
    location: Annotated[str, "City name"],
    units: str = "celsius"
) -> str:
    """Get current weather for a location."""
    return f"Weather in {location}: 22°C"

# Utilisation
tool.invoke({"location": "Paris"})
```

#### Chains

```python
from langchain_core.runnables import RunnablePassthrough, RunnableParallel
from operator import itemgetter

# Chaîne séquentielle
chain = prompt | model | parser

# Chaîne avec assignation
chain = (
    RunnablePassthrough.assign(
        context=itemgetter("question") | retriever
    )
    | prompt
    | model
)

# Chaîne parallèle
parallel_chain = {
    "joke": joke_prompt | model | parser,
    "poem": poem_prompt | model | parser,
    "fact": fact_prompt | model | parser
}
```

#### Agents

```python
from langchain.agents import create_agent

agent = create_agent(
    model="openai:gpt-4",
    tools=[tool1, tool2],
    system_prompt="You are a helpful assistant."
)

# Utilisation
result = agent.invoke({
    "messages": [("user", "What's the weather?")]
})
```

### Memory

```python
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory

history = ChatMessageHistory()
history.add_user_message("Hello")
history.add_ai_message("Hi there!")
messages = history.messages
```

### Callbacks

```python
from langchain_core.callbacks import BaseCallbackHandler

class CustomCallback(BaseCallbackHandler):
    def on_llm_start(self, serialized, prompts, **kwargs):
        print(f"LLM started with {len(prompts)} prompts")
    
    def on_llm_end(self, response, **kwargs):
        print(f"LLM finished")

chain.invoke(input, config={"callbacks": [CustomCallback()]})
```

## LangGraph API

### StateGraph

```python
from langgraph.graph import StateGraph, MessagesState, START, END
from typing_extensions import TypedDict
from typing import Annotated
from langgraph.graph.message import add_messages

# Définir l'état
class State(TypedDict):
    messages: Annotated[list, add_messages]
    user_id: str

# Créer le graph
builder = StateGraph(State)
builder.add_node("node_name", node_function)
builder.add_edge(START, "node_name")
builder.add_edge("node_name", END)
graph = builder.compile()
```

### Nodes

```python
def node_function(state: State) -> dict:
    """Fonction de nœud qui retourne des mises à jour d'état."""
    return {"messages": [new_message]}

# Avec Command pour contrôle de flux
from langgraph.types import Command
from typing import Literal

def node_with_command(state: State) -> Command[Literal["next_node", END]]:
    return Command(
        update={"messages": [new_message]},
        goto="next_node"
    )
```

### Edges

```python
# Arête simple
builder.add_edge("node_a", "node_b")

# Arête conditionnelle
def should_continue(state: State) -> str:
    if condition:
        return "node_a"
    return END

builder.add_conditional_edges(
    "node",
    should_continue,
    {
        "node_a": "node_a",
        END: END
    }
)
```

### Checkpointing

```python
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.sqlite import SqliteSaver

# Mémoire (dev)
checkpointer = InMemorySaver()

# PostgreSQL (production)
checkpointer = PostgresSaver.from_conn_string(DB_URI)

# SQLite (dev/test)
checkpointer = SqliteSaver.from_conn_string("checkpoints.db")

# Compiler avec checkpointer
graph = builder.compile(checkpointer=checkpointer)

# Utiliser avec thread_id
config = {"configurable": {"thread_id": "1"}}
result = graph.invoke(input, config)
```

### State Management

```python
# Obtenir l'état actuel
config = {"configurable": {"thread_id": "1"}}
snapshot = graph.get_state(config)

# Obtenir l'historique
for checkpoint in graph.get_state_history(config):
    print(checkpoint.values)
    print(checkpoint.config)

# Reprendre depuis un checkpoint
time_travel_config = {
    "configurable": {
        "thread_id": "1",
        "checkpoint_id": "previous-checkpoint-id"
    }
}
graph.invoke(input, config=time_travel_config)
```

### Streaming

```python
# Streaming des valeurs complètes
for chunk in graph.stream(input, stream_mode="values"):
    print(chunk)

# Streaming des mises à jour
for chunk in graph.stream(input, stream_mode="updates"):
    print(chunk)

# Streaming des messages uniquement
for chunk in graph.stream(input, stream_mode="messages"):
    print(chunk)
```

### Prebuilt Agents

```python
from langgraph.prebuilt import create_react_agent, ToolNode

# Agent ReAct simple
agent = create_react_agent(model, tools)

# ToolNode pour exécuter des outils
tool_node = ToolNode(tools)
```

### Multi-Agent

```python
from langgraph.types import Command
from typing import Literal

def supervisor(state: MessagesState) -> Command[Literal["agent_1", "agent_2", END]]:
    # Logique de routage
    return Command(goto="agent_1")

builder = StateGraph(MessagesState)
builder.add_node("supervisor", supervisor)
builder.add_node("agent_1", agent_1)
builder.add_node("agent_2", agent_2)
```

### Store (PostgreSQL)

```python
from langgraph.store.postgres import PostgresStore
from langgraph.store.base import BaseStore

with PostgresStore.from_conn_string(DB_URI) as store:
    def node_with_store(state: State, *, store: BaseStore):
        # Utiliser le store
        store.put(namespace, key, value)
        results = store.search(namespace, query)
        return {"messages": [response]}
    
    graph = builder.compile(store=store)
```

## Configuration

### RunnableConfig

```python
from langchain_core.runnables import RunnableConfig

config = RunnableConfig(
    tags=["production"],
    metadata={"user_id": "123"},
    callbacks=[callback],
    configurable={
        "thread_id": "1",
        "checkpoint_id": "abc"
    }
)

chain.invoke(input, config=config)
```

### Environment Variables

```bash
# LLM Providers
OPENAI_API_KEY=your-key
ANTHROPIC_API_KEY=your-key

# LangSmith (Observability)
LANGSMITH_API_KEY=your-key
LANGSMITH_TRACING=true
LANGSMITH_PROJECT=my-project

# Database (Checkpointing)
DATABASE_URL=postgresql://user:pass@host/db
```

## Ressources

- [Documentation LangChain API](https://python.langchain.com/docs/)
- [Documentation LangGraph API](https://langchain-ai.github.io/langgraph/)
- [Référence LangChain](https://reference.langchain.com/python/)

