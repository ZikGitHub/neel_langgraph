from langchain.agents import tool, create_react_agent
import datetime
from langchain_community.tools import TavilySearchResults, DuckDuckGoSearchResults
from langchain import hub
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
load_dotenv()


llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash")


@tool
def get_system_time(format: str = "%Y-%m-%d %H:%M:%S"):
    """ Returns the current date and time in the specified format."""

    current_time = datetime.datetime.now().strftime(format)
    return current_time


# search_tool = TavilySearchResults(search_depth='basic')
search_tool = DuckDuckGoSearchResults()

react_prompt = hub.pull("hwchase17/react")


tools = [get_system_time, search_tool]


react_agent_runnable = create_react_agent(
    tools=tools,
    llm=llm,
    prompt=react_prompt
)
