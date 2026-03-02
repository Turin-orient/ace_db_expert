
import os
import requests
from dotenv import load_dotenv

def verify():
    load_dotenv()
    
    api_key = os.getenv('AZURE_OPENAI_API_KEY')
    deployment = os.getenv('DEFAULT_AZURE_OPENAI_DEPLOYMENT')
    api_version = os.getenv('AZURE_OPENAI_API_VERSION')
    
    # Using the suffixed hostname that nslookup shows
    host = "ace-paper.cognitiveservices.azure.com.orientsoftware.net"
    
    url = f"https://{host}/openai/deployments/{deployment}/chat/completions?api-version={api_version}"
    
    headers = {
        "api-key": api_key,
        "Content-Type": "application/json"
    }
    
    payload = {
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 5
    }
    
    print(f"Testing URL: {url}")
    
    try:
        import urllib3
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
        
        response = requests.post(url, headers=headers, json=payload, verify=False, timeout=15)
        
        print(f"\nStatus Code: {response.status_code}")
        if response.status_code == 200:
            print("✅ Success!")
            print(f"Response: {response.json()['choices'][0]['message']['content']}")
        else:
            print("❌ Failed!")
            print(f"Response: {response.text}")
            
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == '__main__':
    verify()
