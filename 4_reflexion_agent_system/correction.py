from pydantic import BaseModel, Field
from typing import List
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from datetime import datetime
from langchain_ollama import ChatOllama
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import PydanticToolsParser
from langchain_core.messages import HumanMessage
import json
from typing import List
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage, HumanMessage
from langchain_community.tools import TavilySearchResults
from typing import List, Any
from langchain_core.messages import BaseMessage, ToolMessage, AIMessage
from langgraph.graph import MessageGraph, END
from dotenv import load_dotenv

load_dotenv()


class Reflection(BaseModel):
    missing: str = Field(description="Critique of what is missing.")
    superfluous: str = Field(description="Critique of what is superfluous.")


class AnswerQuestion(BaseModel):
    """Answers the question"""

    answer: str = Field(description="~250 words detailed answer to the question.")

    search_queries: List[str] = Field(
        description=" 1-3 search queries for the researching improvements to address the critique of your current answer."
    )

    reflection: Reflection = Field(description="your reflection on the initial answer")


class RevisedAnswer(BaseModel):
    """Revise your original answer to your question, including reflections and new search queries."""

    answer: str = Field(
        description="The revised ~250 word detailed answer to the question, with numerical citations."
    )

    references: List[str] = Field(
        description="A list of reference URLs used for the revision. E.g., ['https://example.com', 'https://another.com']"
    )

    search_queries: List[str] = Field(
        description="1-3 new search queries for researching further improvements to the revised answer."
    )
    reflection: Reflection = Field(
        description="Your reflection on the revised answer, critiquing what's missing and superfluous."
    )


pydantic_parser = PydanticToolsParser(tools=[AnswerQuestion])


actor_prompt_template = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are expert AI researcher.
         current time: {time}
         Follow these instructions carefully:
         1. {first_instruction}
         2. Provide a reflection on your answer. This reflection must be structured with two components:
            - 'missing: A critique of what is missing from your answer.
            - 'superfluous': A critique of what is superfluous in your answer.
         3. After the reflection, list 1-3 search queries separately for researching improvements. These queries should not be part of the 'missing' or 'superfluous' critiques.""",
        ),
        MessagesPlaceholder(variable_name="messages"),
        (
            "system",
            "Answer the user's question above using the required pydantic format. Ensure your reflection strictly follows the 'missing' and 'superfluous' structure.",
        ),
    ]
)


revise_instructions = """Revise your previous answer using the new information.
    - you should use the previous critique to add important information to your answer.
        - You MUST include numerical citations in your revised answer to ensure it can be verified.
        - Add a 'references' section to the bottom of your ansewr (which does not count towards the word limit).
                - [1] https"//example.com
                - [2] https"//example.com
    - You should use the previous critique to remove superfluous information from your answer and make SURE it is not more than ~250 words.
"""


first_responder_prompt_template = actor_prompt_template.partial(
    time=lambda: datetime.now().isoformat()
).partial(first_instruction="Provide a detailed ~250 word answer.")

# Define the correct prompt template for the revisor
revisor_prompt_template = actor_prompt_template.partial(
    time=lambda: datetime.now().isoformat()
).partial(first_instruction=revise_instructions)


llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash")


# Chain for the first responder
first_responder_chain = first_responder_prompt_template | llm.bind_tools(
    tools=[AnswerQuestion], tool_choice="AnswerQuestion"
)

validator = PydanticToolsParser(tools=[AnswerQuestion])

# Chain for the revisor, using the correct prompt template
revisor_chain = revisor_prompt_template | llm.bind_tools(
    tools=[RevisedAnswer], tool_choice="RevisedAnswer"
)


# creat the Tavily search tool
tavily_tool = TavilySearchResults(max_results=5)


# Function to execute search queries from AnswerQuestion tool calls
def execute_tools_func(state: List[BaseMessage]) -> List[BaseMessage]:
    last_ai_message = state[-1]

    # only proceed if last ai message is an AIMessage and has tool_calls
    if not isinstance(last_ai_message, AIMessage) or not hasattr(
        last_ai_message, "tool_calls"
    ):
        return []

    tool_calls = getattr(last_ai_message, "tool_calls", None)
    if not tool_calls:
        return []

    tool_messages = []

    for tool_call in tool_calls:
        if tool_call["name"] in ["AnswerQuestion", "RevisedAnswer"]:
            call_id = tool_call["id"]
            search_queries = tool_call["args"].get("search_queries", [])

            query_results = {}
            for query in search_queries:
                result = tavily_tool.invoke(query)
                query_results[query] = result

            # Create a tool message with the results
            tool_messages.append(
                ToolMessage(content=json.dumps(query_results), tool_call_id=call_id)
            )

    return tool_messages


def run_first_responder(state: List[BaseMessage]) -> BaseMessage:
    print("\n --- Running Node: Draft (run_first_responder) --- ")

    # The first responder chain expects a dictionary with a 'message' key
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
    print(
        f"DEBUG execute_tools_node: Input state (last message): {state[-1] if state else 'Empty state'}"
    )
    if not state or not isinstance(state[-1], AIMessage):
        print(
            "DEBUG execute_tools_node: Last message is not an AIMessage. Skipping tool execution."
        )
        return []

    ai_message = state[-1]
    if not hasattr(ai_message, "tool_calls") or not ai_message.tool_calls:
        print("DEBUG execute_tools_node: No tool_calls found on the last AIMessage.")
        return []

    print(
        f"DEBUG execute_tools_node: Tool calls on last AIMessage: {ai_message.tool_calls}"
    )
    results = execute_tools_func(state)
    print(f"DEBUG execute_tools_node: Results from tool execution: {results}")
    return results


graph = MessageGraph()
MAX_ITERATIONS = 2


graph.add_node("draft", run_first_responder)
graph.add_node("execute_tools", execute_tools_node)
graph.add_node("revisor", run_revisor)

graph.add_edge("draft", "execute_tools")
graph.add_edge("execute_tools", "revisor")


def event_loop(state: List[BaseMessage]) -> str:
    print("\n --- Conditional Edge: event_loop --- ")

    count_tool_visits = sum(isinstance(item, ToolMessage) for item in state)
    num_iterations = count_tool_visits
    print(count_tool_visits)

    if num_iterations >= MAX_ITERATIONS:
        return END
    return "execute_tools"


graph.add_conditional_edges("revisor", event_loop)

graph.set_entry_point("draft")
app = graph.compile()


print("--- Compiled Graph Mermaid Diagram ---")
print(app.get_graph().draw_mermaid())  # printable=False for cleaner diagram if needed

response = app.invoke("Write about how small business can leverage AI to grow.")

if (
    isinstance(response, list)
    and response
    and isinstance(response[-1], AIMessage)
    and getattr(response[-1], "tool_calls", None)
):
    # Assuming the last message is an AIMessage with tool_calls
    # and the relevant answer is in the first tool_call's arguments.
    print("Final Answer:", response[-1].tool_calls[0]["args"].get("answer"))
print("Full response state:", response)
