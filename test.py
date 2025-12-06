from langchain_community.tools import DuckDuckGoSearchRun

search = DuckDuckGoSearchRun()

def test_duckduckgo_search(query: str) -> str:
    return search.run(query)


if __name__ == "__main__":
    query = "what is the latest weather in the Philippines?"
    result = test_duckduckgo_search(query)
    print(f"Search results for '{query}':\n{result}")