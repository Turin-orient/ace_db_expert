
import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Add project root to path
sys.path.append(os.getcwd())

from utils import initialize_clients
from playbook_to_book import convert_playbook_to_book

def test_conversion():
    load_dotenv()
    
    # 1. Setup paths
    log_dir = Path("logs/phase3_batch_run")
    playbook_path = log_dir / "final_playbook.txt"
    output_path = log_dir / "test_playbook_book.md"
    
    if not playbook_path.exists():
        print(f"❌ Playbook not found at {playbook_path}")
        return

    print(f"📖 Reading playbook from {playbook_path}...")
    with open(playbook_path, "r", encoding="utf-8") as f:
        playbook_text = f.read()
        
    # 2. Initialize Client (using Azure as per config)
    print("🔌 Initializing API Client...")
    try:
        # We use 'azure' as hardcoded in batch runner
        gen_client, _, _ = initialize_clients("azure")
        model = os.getenv("DEFAULT_AZURE_OPENAI_DEPLOYMENT", "gpt-5-mini")
        print(f"✅ Client initialized. Model: {model}")
    except Exception as e:
        print(f"❌ Failed to init client: {e}")
        return

    # 3. Run Conversion
    print("🚀 Starting conversion...")
    try:
        book_content = convert_playbook_to_book(
            playbook_text, 
            gen_client, 
            model,
            "azure"
        )
        
        # 4. Save Output
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(book_content)
            
        print(f"✅ Conversion successful! Output saved to: {output_path}")
        print("-" * 50)
        print("First 500 chars of output:")
        print(book_content[:500])
        print("-" * 50)
        
    except Exception as e:
        print(f"❌ Conversion failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_conversion()
