from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain.agents import initialize_agent, tool, AgentType
from langchain_community.tools import TavilySearchResults
from datetime import datetime


load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash-preview-05-20")

search_tool = TavilySearchResults(search_depth="advanced")

@tool
def get_system_time(format: str = "%Y-%m-%d %H:%M:%S") -> str:
    """ Returns the current date and time in the specified format. """

    current_time = datetime.now()
    return current_time.strftime(format)


tools = [search_tool, get_system_time]

agent = initialize_agent(tools=tools, llm=llm, agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION, verbose=True)
agent.invoke({"input": "What is the capital of France, tell me a joke about it?"})
