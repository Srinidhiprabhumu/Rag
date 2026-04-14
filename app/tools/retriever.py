"""
Tool 1: Web Search - Real web search using DuckDuckGo
"""

from langchain_core.tools import tool

try:
    from ddgs import DDGS
except ImportError:
    from duckduckgo_search import DDGS


@tool
def web_search(query: str) -> str:
    """
    Search the web for real information about a topic.
    
    Args:
        query: What to search for (e.g., "React salary demand 2026")
    
    Returns:
        Search results with relevant information
    """
    try:
        ddgs = DDGS(timeout=10)
        results = ddgs.text(query, max_results=3)
        
        if not results:
            return f"No search results found for: {query}"
        
        # Format results
        output = f"Search results for '{query}':\n\n"
        for i, result in enumerate(results, 1):
            output += f"{i}. {result['title']}\n"
            output += f"   {result['body'][:200]}...\n"
            output += f"   Source: {result['href']}\n\n"
        
        return output
    
    except Exception as e:
        return f"Error searching: {str(e)}"


def get_search_tool():
    """Get the web search tool"""
    return web_search

