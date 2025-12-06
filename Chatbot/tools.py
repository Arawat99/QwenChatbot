from langchain_community.tools import DuckDuckGoSearchRun
from langchain.tools import tool


search_tool = DuckDuckGoSearchRun()

@tool
def duckduckgo_search(query: str) -> str:
    """Search the web using DuckDuckGo. 
    Useful for when you need to find information that is not in your training data."""
    return search_tool.run(query)