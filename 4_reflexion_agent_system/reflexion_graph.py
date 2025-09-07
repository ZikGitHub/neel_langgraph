from typing import List, Dict, Any

from langchain_core.messages import BaseMessage, ToolMessage, AIMessage
from langgraph.graph import MessageGraph, END
from schema import AnswerQuestion
from chains import first_responder_chain, revisor_chain
from execute_tools import execute_tools as execute_tools_func # Renamed to avoid conflict


graph = MessageGraph()
MAX_ITERATIONS = 2

# Wrapper for first_responder_chain to adapt state input
def run_first_responder(state: List[BaseMessage]) -> BaseMessage:
    print("\n--- Running Node: draft (run_first_responder) ---")
    # The first_responder_chain expects a dictionary with a "messages" key
    result = first_responder_chain.invoke({"messages": state})
    print(f"DEBUG run_first_responder: Result from chain: {result}")
    if hasattr(result, "tool_calls") and result.tool_calls:
        print(f"DEBUG run_first_responder: Tool calls found: {result.tool_calls}")
    else:
        print("DEBUG run_first_responder: NO tool_calls found in the result.")
    return result

# Wrapper for revisor_chain to adapt state input
def run_revisor(state: List[BaseMessage]) -> Any:
    print("\n--- Running Node: revisor (run_revisor) ---")
    # The revisor_chain expects a dictionary with a "messages" key
    result = revisor_chain.invoke({"messages": state})
    print(f"DEBUG run_revisor: Result from chain: {result}")
    if hasattr(result, "tool_calls") and result.tool_calls:
        print(f"DEBUG run_revisor: Tool calls found: {result.tool_calls}")
    else:
        print("DEBUG run_revisor: NO tool_calls found in the result.")
    return result

# Wrapper for execute_tools to add logging
def execute_tools_node(state: List[BaseMessage]) -> List[BaseMessage]:
    print("\n--- Running Node: execute_tools ---")
    print(f"DEBUG execute_tools_node: Input state (last message): {state[-1] if state else 'Empty state'}")
    if not state or not isinstance(state[-1], AIMessage):
        print("DEBUG execute_tools_node: Last message is not an AIMessage. Skipping tool execution.")
        return []
    
    ai_message = state[-1]
    if not hasattr(ai_message, "tool_calls") or not ai_message.tool_calls:
        print("DEBUG execute_tools_node: No tool_calls found on the last AIMessage.")
        return []
        
    print(f"DEBUG execute_tools_node: Tool calls on last AIMessage: {ai_message.tool_calls}")
    results = execute_tools_func(state)
    print(f"DEBUG execute_tools_node: Results from tool execution: {results}")
    return results

graph.add_node("draft", run_first_responder)
graph.add_node("execute_tools", execute_tools_node)
graph.add_node("revisor", run_revisor)

graph.add_edge("draft", "execute_tools")
graph.add_edge("execute_tools", "revisor")

def event_loop(state: List[BaseMessage]) -> str:
    print("\n--- Conditional Edge: event_loop ---")
    # print(f"DEBUG event_loop: Current full state: {state}")
    count_tool_visits = sum(isinstance(item, ToolMessage) for item in state)
    num_iterations = count_tool_visits
    if num_iterations >= MAX_ITERATIONS:
        return END
    return "execute_tools"


graph.add_conditional_edges(
    'revisor',
    event_loop
)

graph.set_entry_point("draft")

app = graph.compile()

print("--- Compiled Graph Mermaid Diagram ---")
print(app.get_graph().draw_mermaid()) # Removed unsupported 'printable' parameter

response = app.invoke("Write about how small business can leverage AI to grow.")

if isinstance(response, list) and response and isinstance(response[-1], AIMessage) and getattr(response[-1], "tool_calls", None):
    # Assuming the last message is an AIMessage with tool_calls
    # and the relevant answer is in the first tool_call's arguments.
    print("Final Answer:", response[-1].tool_calls[0]["args"].get("answer"))
print("Full response state:", response)
