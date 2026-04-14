"""
Router - Routes to ReAct Agent
"""

from app.agent.controller import ReactAgent


class Router:
    """Routes requests to ReAct agent"""
    
    def __init__(self):
        self.agent = ReactAgent()
    
    def handle(self, question: str):
        """Handle user question with ReAct agent"""
        return self.agent.run(question)


def create_router():
    return Router()
