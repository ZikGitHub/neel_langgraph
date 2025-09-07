from typing import List, Sequence
from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph import END, MessageGraph
from chains import generation_chain, reflection_chain

load_dotenv()


graph = MessageGraph()

# create graph
REFLECT = 'reflect'
GENERATE = 'generate'


def generate_node(state: Sequence[BaseMessage]):
    return generation_chain.invoke({
        'messages': state
    })


def reflect_node(state: Sequence[BaseMessage]) -> Sequence[BaseMessage]:
    response = reflection_chain.invoke({
        'messages': state
    })
    return [HumanMessage(content=response.content)]


graph.add_node(GENERATE, generate_node)
graph.add_node(REFLECT, reflect_node)
graph.set_entry_point(GENERATE)

def should_continue(state: Sequence[BaseMessage]) -> str:
    """
    Determines the next step after a generation.
    If the number of messages is greater than 2 (i.e., initial user message,
    first AI generation, and we are deciding after the first generation),
    it means one reflection cycle can occur. After the reflection and
    subsequent regeneration, the message count will be 4, then we end.
    """
    if (len(state) > 6):
        return END
    return REFLECT

graph.add_conditional_edges(
    GENERATE,
    should_continue,
    {
        REFLECT: REFLECT,
        END: END
    }
)
graph.add_edge(REFLECT, GENERATE)

app = graph.compile()

print(app.get_graph().draw_mermaid())
app.get_graph().print_ascii()

response = app.invoke(HumanMessage(content="AI Agents taking over content creation."))

print(response)
