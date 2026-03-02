
import os
import requests
from dotenv import load_dotenv

def verify():
    load_dotenv()
    
    api_key = os.getenv('AZURE_OPENAI_API_KEY')
    deployment = os.getenv('DEFAULT_AZURE_OPENAI_DEPLOYMENT')
    api_version = os.getenv('AZURE_OPENAI_API_VERSION')
    
    # We use the IP we resolved earlier
    ip_address = "40.69.200.124"
    host_header = "ace-paper.cognitiveservices.azure.com"
    
    url = f"https://{ip_address}/openai/deployments/{deployment}/chat/completions?api-version={api_version}"
    
    headers = {
        "api-key": api_key,
        "Host": host_header,
        "Content-Type": "application/json"
    }
    
    payload = {
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 5
    }
    
    print(f"Testing URL: {url}")
    print(f"Host Header: {host_header}")
    
    try:
        # verify=False is needed because we are connecting to an IP and the cert is for a hostname
        import urllib3
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
        
        response = requests.post(url, headers=headers, json=payload, verify=False, timeout=10)
        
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
