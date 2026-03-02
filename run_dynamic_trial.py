"""
run_dynamic_trial.py
====================
Quick trial of the Dynamic Playbook ACE system on 5 training samples.
Uses the existing playbook from logs/phase3_batch_run/final_playbook.txt.
"""

import os
import sys
import json
from pathlib import Path
from dotenv import load_dotenv

# Add project root to path
sys.path.append(os.getcwd())
load_dotenv()

from dynamic_ace import DynamicACE
from eval.finance.data_processor import DataProcessor

def main():
    # --- CONFIGURATION ---
    DATA_FILE = "eval/finance/data/finer_train_batched_1000_samples.jsonl"
    PLAYBOOK_FILE = "logs/phase3_batch_run/final_playbook.txt"
    SAVE_DIR = "logs/dynamic_trial"
    NUM_TRAIN = 5   # Small batch for trial
    NUM_VAL = 3     # Small validation set

    print("\n" + "=" * 70)
    print("🚀 DYNAMIC PLAYBOOK ACE — TRIAL RUN")
    print("=" * 70)

    # 1. Load Data
    processor = DataProcessor(task_name="finer")
    raw_data = []
    with open(DATA_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            raw_data.append(json.loads(line))

    processed_data = processor.process_task_data(raw_data)

    # Use a small batch
    train_samples = processed_data[0:NUM_TRAIN]
    val_samples = processed_data[NUM_TRAIN:NUM_TRAIN + NUM_VAL]

    # Truncate context for speed
    for task in train_samples + val_samples:
        if len(task.get('context', '')) > 2000:
            task['context'] = task['context'][:2000] + "..."

    print(f"✅ Data loaded: {NUM_TRAIN} train, {NUM_VAL} val samples")

    # 2. Load existing playbook
    initial_playbook = None
    if Path(PLAYBOOK_FILE).exists():
        with open(PLAYBOOK_FILE, 'r', encoding='utf-8') as f:
            initial_playbook = f.read()
        print(f"✅ Loaded legacy playbook ({len(initial_playbook)} chars)")
    else:
        print("⚠️  No existing playbook found, starting from scratch")

    # 3. Initialize DynamicACE
    model = os.getenv("DEFAULT_AZURE_OPENAI_DEPLOYMENT", "gpt-5-mini")
    api_provider = os.getenv("API_PROVIDER", "azure")

    print(f"🔧 API Provider: {api_provider}")
    print(f"🔧 Model: {model}")

    ace = DynamicACE(
        api_provider=api_provider,
        generator_model=model,
        reflector_model=model,
        curator_model=model,
        max_tokens=6000,
        initial_playbook=initial_playbook,
    )

    print(f"✅ DynamicACE initialized with {len(ace.playbook)} rules in vector store")

    # 4. Run training
    config = {
        "task_name": "finer_dynamic_trial",
        "num_epochs": 1,
        "max_num_rounds": 1,         # Only 1 reflection round for speed
        "curator_frequency": 1,      # Curate every step
        "eval_steps": NUM_TRAIN,     # Eval at end
        "save_steps": NUM_TRAIN,     # Save at end
        "json_mode": False,
        "no_ground_truth": False,
        "save_dir": SAVE_DIR,
        "test_workers": 1,           # Sequential for trial
    }

    results = ace.run(
        mode="offline",
        train_samples=train_samples,
        val_samples=val_samples,
        data_processor=processor,
        config=config,
    )

    print("\n" + "=" * 70)
    print("📊 TRIAL RESULTS")
    print("=" * 70)
    print(json.dumps(results, indent=2, default=str))

    print(f"\n🏁 Done! Playbook now has {len(ace.playbook)} rules.")
    print(f"   Results saved to: {SAVE_DIR}")


if __name__ == "__main__":
    main()
