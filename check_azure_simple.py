
import os
import sys
from dotenv import load_dotenv
import openai

def check():
    print("--- Loading .env ---")
    load_dotenv()
    
    # Manually adding the suffix that nslookup shows
    endpoint = os.getenv('AZURE_OPENAI_ENDPOINT').replace("azure.com", "azure.com.orientsoftware.net")
    api_key = os.getenv('AZURE_OPENAI_API_KEY')
    api_version = os.getenv('AZURE_OPENAI_API_VERSION')
    deployment = os.getenv('DEFAULT_AZURE_OPENAI_DEPLOYMENT')
    
    print(f"Suffixed Endpoint: {endpoint}")
    print(f"API Version: {api_version}")
    print(f"Deployment: {deployment}")
    
    if not all([endpoint, api_key, api_version, deployment]):
        print("Missing environment variables!")
        return
    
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

if __name__ == '__main__':
    check()
