"""Grok LLM."""

import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

class GrokLLM:
    def __init__(self):
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY not set")
        self.client = OpenAI(
            api_key=api_key,
            base_url="https://api.groq.com/openai/v1"
        )

    def generate(self, query: str, context_docs: list) -> str:
        context = "\n\n".join([doc.page_content for doc in context_docs])
        prompt = f"Answer based on context:\n{context}\n\nQuery: {query}\n\nAnswer:"
        
        response = self.client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=1024
        )
        return response.choices[0].message.content
