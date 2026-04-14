"""
Quick test - see if both tools work
"""

from app.tools.retriever import create_web_search_tool
from app.tools.analyzer import create_analyzer_tool

print("=" * 60)
print("TESTING TWO TOOLS")
print("=" * 60)

# Test Tool 1: Web Search
print("\n✅ TOOL 1: WEB SEARCH")
search = create_web_search_tool()
react_info = search("react")
print(f"Search for 'react':\n{react_info}")

ai_info = search("ai")
print(f"\nSearch for 'ai':\n{ai_info}")

# Test Tool 2: Analyzer
print("\n\n✅ TOOL 2: ANALYZER")
print("(Analyzing React info with Grok...):")
analyzer = create_analyzer_tool()
analysis = analyzer.analyze(react_info)
print(f"\n{analysis}")

print("\n" + "=" * 60)
print("BOTH TOOLS WORKING!")
print("=" * 60)
