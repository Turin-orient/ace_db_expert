
import os
import socket
import sys
from dotenv import load_dotenv
import openai

# Monkeypatch socket to resolve the Azure host manually
original_getaddrinfo = socket.getaddrinfo
def patched_getaddrinfo(*args, **kwargs):
    host = args[0]
    if host == 'ace-paper.cognitiveservices.azure.com':
        return [(socket.AF_INET, socket.SocketKind.SOCK_STREAM, 6, '', ('40.69.200.124', 443))]
    return original_getaddrinfo(*args, **kwargs)

socket.getaddrinfo = patched_getaddrinfo

def check():
    print("--- Loading .env ---")
    load_dotenv()
    
    endpoint = os.getenv('AZURE_OPENAI_ENDPOINT')
    api_key = os.getenv('AZURE_OPENAI_API_KEY')
    api_version = os.getenv('AZURE_OPENAI_API_VERSION')
    deployment = os.getenv('DEFAULT_AZURE_OPENAI_DEPLOYMENT')
    
    print(f"Endpoint: {endpoint}")
    print(f"API Version: {api_version}")
    print(f"Deployment: {deployment}")
    
    print("\n--- Initializing Client ---")
    client = openai.AzureOpenAI(
        api_key=api_key,
        azure_endpoint=endpoint,
        api_version=api_version
    )
    
    print("\n--- Sending Test Request ---")
    try:
        response = client.chat.completions.create(
            model=deployment,
            messages=[{"role": "user", "content": "Hi"}],
            max_completion_tokens=5
        )
        print("\n--- Success! ---")
        print(f"Response: {response.choices[0].message.content}")
        print(f"Tokens: {response.usage.total_tokens}")
    except Exception as e:
        print("\n--- Failure! ---")
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    check()
