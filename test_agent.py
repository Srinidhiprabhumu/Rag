#!/usr/bin/env python
"""
Quick test script for the ReAct Agent
"""

from app.agent.controller import ReactAgent

def test_agent():
    """Test the ReAct agent with sample questions"""
    questions = [
        "Should I learn React or Python?",
        "Compare Node.js vs Python for backend",
        "What's better: TypeScript or JavaScript?"
    ]
    
    agent = ReactAgent()
    
    for q in questions:
        print(f"\n{'='*60}")
        print(f"Question: {q}")
        print('='*60)
        result = agent.run(q, max_iterations=3)
        print(f"\nResult saved: {len(result)} characters")

if __name__ == "__main__":
    test_agent()
