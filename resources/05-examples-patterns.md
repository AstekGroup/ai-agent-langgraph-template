# Exemples et Patterns - LangChain et LangGraph

**Date de mise à jour : Novembre 2025**

## Patterns LangChain

### 1. Chaîne Simple avec LCEL

```python
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

model = ChatOpenAI(model="gpt-4")
prompt = ChatPromptTemplate.from_template("Tell me a joke about {topic}")
chain = prompt | model | StrOutputParser()

result = chain.invoke({"topic": "programmers"})
```

### 2. Chaîne avec Mémoire Conversationnelle

```python
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}")
])

chain = prompt | model | StrOutputParser()

chat_history = []
response1 = chain.invoke({
    "input": "My name is Alice",
    "chat_history": chat_history
})

chat_history.extend([
    HumanMessage(content="My name is Alice"),
    AIMessage(content=response1)
])

response2 = chain.invoke({
    "input": "What's my name?",
    "chat_history": chat_history
})
```

### 3. RAG (Retrieval-Augmented Generation)

```python
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.runnables import RunnablePassthrough
from operator import itemgetter

# Préparation des documents
documents = ["LangChain est un framework...", ...]
text_splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)
splits = text_splitter.create_documents(documents)

# Vector store
vectorstore = Chroma.from_documents(
    documents=splits,
    embedding=OpenAIEmbeddings()
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

# Chaîne RAG
prompt = ChatPromptTemplate.from_template("""
Answer based only on context:

{context}

Question: {question}
""")

rag_chain = (
    RunnablePassthrough.assign(
        context=itemgetter("question") | retriever | 
        (lambda docs: "\n\n".join(doc.page_content for doc in docs))
    )
    | prompt
    | model
    | StrOutputParser()
)

answer = rag_chain.invoke({"question": "What is LCEL?"})
```

### 4. Agent avec Outils

```python
from langchain_core.tools import tool
from langchain.agents import create_agent

@tool
def get_weather(location: str) -> str:
    """Get weather for a location."""
    return f"Weather in {location}: 22°C"

agent = create_agent(
    model="openai:gpt-4",
    tools=[get_weather],
    system_prompt="You are a helpful assistant."
)

result = agent.invoke({
    "messages": [("user", "What's the weather in Paris?")]
})
```

### 5. Exécution Parallèle

```python
parallel_chain = {
    "joke": joke_prompt | model | StrOutputParser(),
    "poem": poem_prompt | model | StrOutputParser(),
    "fact": fact_prompt | model | StrOutputParser()
}

results = parallel_chain.invoke({"topic": "ocean"})
```

### 6. Routage Conditionnel

```python
from langchain_core.runnables import RunnableBranch

def classify_question(data):
    question = data["question"].lower()
    if "technical" in question:
        return "technical"
    return "casual"

branch = RunnableBranch(
    (lambda x: classify_question(x) == "technical", technical_prompt | model),
    casual_prompt | model
)

chain = RunnablePassthrough.assign(classification=classify_question) | branch
```

### 7. Sortie Structurée avec Pydantic

```python
from pydantic import BaseModel, Field

class Person(BaseModel):
    name: str = Field(description="Full name")
    age: int = Field(description="Age in years")
    interests: list[str] = Field(description="Hobbies")

structured_model = model.with_structured_output(Person)
person = structured_model.invoke("Extract info from: John is 34...")
```

### 8. Fallbacks et Retry

```python
from langchain_core.runnables import RunnableWithFallbacks

primary_model = ChatOpenAI(model="gpt-4", timeout=5)
fallback_model = ChatAnthropic(model="claude-3-5-sonnet")

chain = (
    prompt
    | primary_model.with_fallbacks([fallback_model])
    | StrOutputParser()
)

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

## Patterns LangGraph

### 1. Graph Simple

```python
from langgraph.graph import StateGraph, MessagesState, START, END

def call_model(state: MessagesState):
    response = model.invoke(state["messages"])
    return {"messages": [response]}

builder = StateGraph(MessagesState)
builder.add_node("agent", call_model)
builder.add_edge(START, "agent")
builder.add_edge("agent", END)
graph = builder.compile()
```

### 2. Graph avec Mémoire

```python
from langgraph.checkpoint.memory import InMemorySaver

checkpointer = InMemorySaver()
graph = builder.compile(checkpointer=checkpointer)

config = {"configurable": {"thread_id": "1"}}
graph.invoke({"messages": [("user", "Hello")]}, config)
```

### 3. Graph avec Outils

```python
from langgraph.prebuilt import ToolNode

tools = [get_weather]
tool_node = ToolNode(tools)
llm_with_tools = model.bind_tools(tools)

def should_continue(state):
    messages = state["messages"]
    last_message = messages[-1]
    if last_message.tool_calls:
        return "tools"
    return END

builder = StateGraph(MessagesState)
builder.add_node("agent", lambda state: {"messages": [llm_with_tools.invoke(state["messages"])]})
builder.add_node("tools", tool_node)
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", should_continue)
builder.add_edge("tools", "agent")
graph = builder.compile()
```

### 4. Agent avec Réflexion

```python
def generation_node(state: State):
    response = model.invoke(state["messages"])
    return {"messages": [response]}

def reflection_node(state: State):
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

### 5. Système Multi-Agents

```python
from langgraph.types import Command
from typing import Literal

def supervisor(state: MessagesState) -> Command[Literal["agent_1", "agent_2", END]]:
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
builder.add_node("agent_2", agent_2)
builder.add_edge(START, "supervisor")
graph = builder.compile()
```

### 6. RAG avec LangGraph

```python
from typing import List
from typing_extensions import TypedDict

class GraphState(TypedDict):
    question: str
    generation: str
    documents: List[str]

def retrieve(state: GraphState):
    documents = retriever.invoke(state["question"])
    return {"documents": documents}

def generate(state: GraphState):
    documents = state["documents"]
    prompt = ChatPromptTemplate.from_template("""
    Context: {context}
    Question: {question}
    """)
    chain = prompt | model | StrOutputParser()
    generation = chain.invoke({
        "context": "\n".join(documents),
        "question": state["question"]
    })
    return {"generation": generation}

def grade(state: GraphState):
    # Évaluer si la génération répond à la question
    grade_prompt = ChatPromptTemplate.from_template("""
    Is the answer sufficient? {generation}
    """)
    # Logique d'évaluation
    return {"should_continue": "yes"}

builder = StateGraph(GraphState)
builder.add_node("retrieve", retrieve)
builder.add_node("generate", generate)
builder.add_node("grade", grade)
builder.add_edge(START, "retrieve")
builder.add_edge("retrieve", "generate")
builder.add_conditional_edges("grade", route_decision)
graph = builder.compile()
```

### 7. Plan-and-Execute

```python
import operator
from typing import Annotated, List, Tuple
from typing_extensions import TypedDict

class PlanExecute(TypedDict):
    input: str
    plan: List[str]
    past_steps: Annotated[List[Tuple], operator.add]
    response: str

def plan(state: PlanExecute):
    plan_prompt = ChatPromptTemplate.from_template("Create a plan: {input}")
    plan_chain = plan_prompt | model | StrOutputParser()
    plan = plan_chain.invoke({"input": state["input"]})
    steps = plan.split("\n")
    return {"plan": steps}

def execute(state: PlanExecute):
    # Exécuter une étape du plan
    return {"past_steps": [(step, result)]}

builder = StateGraph(PlanExecute)
builder.add_node("plan", plan)
builder.add_node("execute", execute)
# Logique de boucle
```

### 8. Human-in-the-Loop

```python
from langgraph.graph import interrupt

def human_review_node(state: State):
    # Interrompre pour obtenir l'approbation humaine
    interrupt("Waiting for human approval")
    return {"approved": True}

def should_continue(state: State):
    if state.get("approved"):
        return "continue"
    return END

builder = StateGraph(State)
builder.add_node("human_review", human_review_node)
builder.add_conditional_edges("human_review", should_continue)
```

### 9. Time Travel (Reprise depuis Checkpoint)

```python
# Obtenir l'historique
config = {"configurable": {"thread_id": "1"}}
checkpoints = []
for checkpoint in graph.get_state_history(config):
    checkpoints.append(checkpoint)

# Reprendre depuis un checkpoint spécifique
time_travel_config = {
    "configurable": {
        "thread_id": "1",
        "checkpoint_id": checkpoints[2].config["configurable"]["checkpoint_id"]
    }
}
graph.invoke(input, config=time_travel_config)
```

### 10. Store pour Mémoire Longue Durée

```python
from langgraph.store.postgres import PostgresStore

with PostgresStore.from_conn_string(DB_URI) as store:
    def node_with_store(state: State, *, store: BaseStore):
        user_id = state["user_id"]
        namespace = ("memories", user_id)
        
        # Rechercher des souvenirs
        memories = store.search(namespace, query=str(state["messages"][-1].content))
        
        # Stocker un nouveau souvenir
        if "remember" in state["messages"][-1].content.lower():
            store.put(namespace, str(uuid.uuid4()), {"data": "memory data"})
        
        return {"messages": [response]}
    
    graph = builder.compile(store=store)
```

## Patterns Avancés

### Pattern Map-Reduce

```python
def map_node(state):
    # Traiter chaque élément en parallèle
    results = [process_item(item) for item in state["items"]]
    return {"partial_results": results}

def reduce_node(state):
    # Combiner les résultats partiels
    final_result = combine_results(state["partial_results"])
    return {"final_result": final_result}
```

### Pattern Supervisor avec Équipes

```python
def team_supervisor(state):
    # Router vers différentes équipes d'agents
    return Command(goto="team_1_supervisor")

def team_1_supervisor(state):
    # Router vers les agents de l'équipe 1
    return Command(goto="team_1_agent_1")

# Architecture hiérarchique
```

### Pattern Self-RAG

```python
def retrieve(state):
    # Récupération initiale
    pass

def generate(state):
    # Génération
    pass

def self_grade(state):
    # Auto-évaluation
    if needs_more_context:
        return "retrieve"
    return "end"
```

## Bonnes Pratiques

1. **Séparation des responsabilités** : Un nœud = une fonction claire
2. **Validation d'état** : Valider l'état à chaque étape
3. **Gestion d'erreurs** : Utiliser des fallbacks et retries
4. **Documentation** : Documenter chaque nœud et arête
5. **Tests** : Tester chaque nœud indépendamment
6. **Checkpointing** : Utiliser des checkpoints pour la persistance
7. **Streaming** : Utiliser le streaming pour l'UX

## Ressources

- [Exemples LangChain](https://python.langchain.com/docs/use_cases/)
- [Exemples LangGraph](https://github.com/langchain-ai/langgraph/tree/main/examples)
- [Tutoriels LangGraph](https://langchain-ai.github.io/langgraph/tutorials/)

