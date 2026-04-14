"""
ReAct Agent - Using Groq LLM with web search and analyzer tools
"""

import os
from dotenv import load_dotenv
from openai import OpenAI
import json

from app.tools.retriever import web_search
from app.tools.analyzer import analyze_pros_cons

load_dotenv()


class GrokLLM:
    """Groq LLM implementation using OpenAI client"""
    
    def __init__(self):
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY not set")
        self.client = OpenAI(
            api_key=api_key, base_url="https://api.groq.com/openai/v1"
        )
    
    def generate(self, prompt: str) -> str:
        """Generate response from Groq"""
        try:
            response = self.client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.7,
                max_tokens=1500
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"Error: {str(e)}"


class ReactAgent:
    """ReAct Agent using real web search + analyzer"""
    
    def __init__(self):
        self.llm = GrokLLM()
        
        self.tools = {
            "web_search": web_search,
            "analyze_pros_cons": analyze_pros_cons
        }
        
        self.tool_descriptions = """Available tools:
1. web_search: Search the web for information. Input: query string
2. analyze_pros_cons: Analyze pros and cons. Input: information to analyze"""
    
    def _execute_tool(self, tool_name: str, tool_input: str) -> str:
        """Execute a tool with the given input"""
        try:
            if tool_name == "web_search":
                result = self.tools[tool_name].invoke({"query": tool_input})
                return result
            elif tool_name == "analyze_pros_cons":
                result = self.tools[tool_name].invoke({"information": tool_input})
                return result
            else:
                return f"Unknown tool: {tool_name}"
        except Exception as e:
            return f"Error executing tool: {str(e)}"
    
    def run(self, question: str, max_iterations: int = 5):
        """Run the ReAct agent on a question"""
        print(f"\n🤔 Analyzing: {question}\n")
        
        # Simple agent loop - ask for action then execute
        conversation = []
        
        system_prompt = f"""You are a helpful assistant that can use tools to answer questions.

{self.tool_descriptions}

When you need to use a tool, respond with:
TOOL: tool_name
INPUT: what to search for

When you have the final answer, respond with:
ANSWER: your answer here"""

        conversation.append({"role": "system", "content": system_prompt})
        conversation.append({"role": "user", "content": f"Question: {question}"})
        
        for i in range(max_iterations):
            # Get LLM response
            full_prompt = "\n".join([f"{msg['role'].upper()}: {msg['content']}" for msg in conversation])
            response = self.llm.generate(full_prompt)
            print(f"💭 LLM: {response[:100]}...")
            
            conversation.append({"role": "assistant", "content": response})
            
            # Check if we have final answer
            if "ANSWER:" in response:
                final_answer = response.split("ANSWER:")[-1].strip()
                print(f"\n✅ Final Answer: {final_answer}\n")
                return final_answer
            
            # Parse tool use
            if "TOOL:" in response and "INPUT:" in response:
                tool_start = response.find("TOOL:") + len("TOOL:")
                tool_end = response.find("\n", tool_start)
                tool_name = response[tool_start:tool_end].strip()
                
                input_start = response.find("INPUT:") + len("INPUT:")
                input_end = response.find("\n", input_start)
                if input_end == -1:
                    input_end = len(response)
                tool_input = response[input_start:input_end].strip()
                
                print(f"🔍 Step {i+1}: Using {tool_name} with '{tool_input[:40]}...'")
                
                # Execute tool
                observation = self._execute_tool(tool_name, tool_input)
                obs_summary = observation[:150] if len(observation) > 150 else observation
                print(f"📝 Result: {obs_summary}...\n")
                
                # Add observation to conversation
                conversation.append({"role": "user", "content": f"Tool result: {observation}"})
            else:
                # Try to get more specific response
                follow_up = "Please use a tool (TOOL: and INPUT:) or provide the final answer (ANSWER:)"
                conversation.append({"role": "user", "content": follow_up})
        
        return "Unable to find answer within max iterations"


def create_react_agent():
    """Create and return the ReAct agent"""
    return ReactAgent()
