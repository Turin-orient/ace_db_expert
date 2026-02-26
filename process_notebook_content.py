import sys
import json
import os

def process_content(input_path, output_path, mode='w'):
    try:
        with open(input_path, 'r', encoding='utf-8') as f:
            content = f.read()
            # The tool output might have line numbers or other artifacts? 
            # The view_file output shows "1: {"status":...}". 
            # I need to handle that if I'm reading the file created by the system.
            # But wait, looking at the previous step, the file content is valid JSON on line 1.
            # "1: {...}" is just how `view_file` displays it. The actual file likely just has the JSON.
            # Let's assume the file content is pure JSON.
            
            data = json.loads(content)
            answer = data.get('answer', '')
            
            if not answer:
                print(f"No answer found in {input_path}")
                return

            with open(output_path, mode, encoding='utf-8') as out:
                out.write(answer + "\n\n")
                
            print(f"Successfully wrote content to {output_path}")

    except json.JSONDecodeError as e:
        print(f"JSON Error: {e}")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python script.py <input_json> <output_md> [mode]")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_file = sys.argv[2]
    mode = sys.argv[3] if len(sys.argv) > 3 else 'w'
    
    process_content(input_file, output_file, mode)
