import requests
import os
from dotenv import load_dotenv

load_dotenv()
key = os.getenv('GROK_API_KEY')

models_to_try = ['grok-1', 'grok-2-latest', 'grok-beta', 'grok']

for model_name in models_to_try:
    response = requests.post(
        'https://api.x.ai/v1/chat/completions',
        headers={
            'Authorization': f'Bearer {key}',
            'Content-Type': 'application/json'
        },
        json={
            'model': model_name,
            'messages': [{'role': 'user', 'content': 'Say hello'}],
            'temperature': 0.5,
            'max_tokens': 100
        },
        timeout=10
    )
    
    print(f'Model: {model_name}, Status: {response.status_code}')
    if response.status_code == 200:
        content = response.json()['choices'][0]['message']['content']
        print(f'✅ Success! Response: {content[:100]}')
        break
    else:
        error_msg = response.text[:150]
        print(f'❌ Error: {error_msg}')
