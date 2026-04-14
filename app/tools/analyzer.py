"""
Tool 2: Analyzer - Analyze using Grok API
"""

from langchain_core.tools import tool
import requests
from dotenv import load_dotenv
import os

load_dotenv()


@tool
def analyze_pros_cons(information: str) -> str:
    """
    Analyze information and generate Pros, Cons, and Recommendation.
    
    Args:
        information: The information to analyze
    
    Returns:
        Structured analysis with Pros, Cons, and Recommendation
    """
    grok_key = os.getenv("GROK_API_KEY")
    if not grok_key:
        return "Error: GROK_API_KEY not set"
    
    prompt = f"""Analyze this information and provide ONLY in this format:

PROS:
- [Pro 1]
- [Pro 2]
- [Pro 3]

CONS:
- [Con 1]
- [Con 2]

RECOMMENDATION:
[Brief recommendation]

Information to analyze:
{information}"""
    
    try:
        response = requests.post(
            "https://api.x.ai/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {grok_key}",
                "Content-Type": "application/json"
            },
            json={
                "model": "grok-beta",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.7,
                "max_tokens": 600
            },
            timeout=30
        )
        
        if response.status_code == 200:
            return response.json()["choices"][0]["message"]["content"]
        else:
            return f"Grok API Error: {response.status_code}"
    except Exception as e:
        return f"Error: {str(e)}"


def get_analyzer_tool():
    """Get the analyzer tool"""
    return analyze_pros_cons

