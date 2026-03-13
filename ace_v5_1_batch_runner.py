"""
==============================================================================
ace_v5_1_batch_runner.py — Batch Runner Cho V5.1 Full Pipeline
==============================================================================

Chạy Data Pipeline bắt đầu từ File JSONL (finer_train_batched_1000_samples.jsonl)
"""

import os
import sys
import json
import time
from pathlib import Path
from datetime import datetime

sys.path.append(os.getcwd())
from ace_v5_1 import ACE_V5_1
from v5_1.models import SystemConfig
from v5_1.playbook_snapshot import export_playbook_snapshot, import_playbook_snapshot
from eval.finance.data_processor import DataProcessor

# CONFIGURATION
EXPERIMENT_NAME = "v5.1_full_pipeline"
DATA_FILE = "eval/finance/data/finer_train_batched_1000_samples.jsonl"
START_IDX = 0
BATCH_SIZE = 1000 # Quick test
OUTPUT_DIR = f"logs/v5_1/{datetime.now().strftime('%Y%m%d_%H%M%S')}"

# Learning Controls
EPOCHS = 3
SNAPSHOT_EVERY_STEPS = 10          # best-playbook tracking granularity
MIN_STEPS_BEFORE_BEST = 30         # avoid saving "lucky" early best
RESTORE_BEST_BEFORE_EPOCH = True   # progressive learning: each epoch starts from best known playbook

# Cross-session accumulation snapshot (workspace-level)
BEST_SNAPSHOT_PATH = "playbook_snapshots/v5_1_best_playbook.json"

def main():
    print("=" * 70)
    print(f"🚀 BẮT ĐẦU CHẠY PIPELINE V5.1 | {EXPERIMENT_NAME}")
    print("=" * 70)
    
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    
    # Kẹp bộ nhớ V5.1 Core Orchestrator
    ace = ACE_V5_1(api_provider="azure", max_token_budget=1500)

    # Đọc chế độ chạy global từ SystemConfig (WITH_GT / NO_GT)
    run_mode = "gt"  # default: WITH GT (offline training)
    try:
        cfg = ace.db_session.query(SystemConfig).filter_by(key="run_mode").first()
        if cfg and cfg.value in ["gt", "no_gt"]:
            run_mode = cfg.value
    except Exception:
        # Nếu DB chưa có bảng hoặc query lỗi, fallback về GT mode
        run_mode = "gt"

    mode_label = "WITH_GT" if run_mode == "gt" else "NO_GT"
    print(f"🔧 Global RUN_MODE (from SystemConfig): {mode_label}")

    # Ensure cross-session best snapshot can be applied (optional)
    if run_mode == "gt" and RESTORE_BEST_BEFORE_EPOCH and os.path.exists(BEST_SNAPSHOT_PATH):
        try:
            print(f"♻️ Restoring best playbook snapshot before training: {BEST_SNAPSHOT_PATH}")
            import_playbook_snapshot(ace.db_session, BEST_SNAPSHOT_PATH, clear_first=True)
        except Exception as e:
            print(f"⚠️ Could not restore best snapshot (continuing with DB state): {e}")
    
    # Ingest baseline rule CHỈ KHI database trống (lần chạy đầu tiên)
    from v5_1.models import PlaybookRule
    existing_count = ace.db_session.query(PlaybookRule).count()
    if existing_count == 0:
        baseline_rule = "Always adhere to core US Accounting principles (US GAAP). Debit first, credit second. Sale of assets must reduce original cost."
        ace.ingest_initial_rules([baseline_rule])
        print(f"✅ Đã Ingest Baseline Data (Size {len(baseline_rule)} ký tự)")
    else:
        print(f"♻️ Đã tìm thấy {existing_count} quy luật từ lần chạy trước → BỘ NHỚ ĐƯỢC GIỮ NGUYÊN (Persistent Memory)")
    
    # Xử lý Data
    processor = DataProcessor(task_name="finer")
    raw_data = []
    with open(DATA_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            raw_data.append(json.loads(line))
            
    processed_samples = processor.process_task_data(raw_data)[START_IDX:START_IDX+BATCH_SIZE]
    print(f"✅ Đã nạp {len(processed_samples)} samples từ {DATA_FILE}")
    
    # Training / Inference Loop (tuỳ theo RUN_MODE) + Multi-epoch progressive learning
    results = []
    total = len(processed_samples)

    print("\n▶️ BẮT ĐẦU VÒNG ĐỜI (LIFECYCLE) LỌC BÁO CÁO")

    best_accuracy = -1.0
    best_meta = {"epoch": None, "step": None, "path": None}

    for epoch in range(1, EPOCHS + 1):
        if run_mode != "gt" and epoch > 1:
            print("ℹ️ NO_GT mode: Multi-epoch is disabled (no learning without GT).")
            break

        if run_mode == "gt" and RESTORE_BEST_BEFORE_EPOCH and best_meta["path"]:
            try:
                print(f"♻️ Epoch {epoch}: restoring best playbook from {best_meta['path']}")
                import_playbook_snapshot(ace.db_session, best_meta["path"], clear_first=True)
            except Exception as e:
                print(f"⚠️ Epoch {epoch}: failed to restore best snapshot, continuing: {e}")

        correct_count = 0
        print(f"\n🧠 EPOCH {epoch}/{EPOCHS} | Starting point: {'BEST_SNAPSHOT' if best_meta['path'] else 'CURRENT_DB'}")

        for i, sample in enumerate(processed_samples):
            step_id = f"e{epoch}_s{i}"
            try:
                res = ace.train_single_sample(
                    task_dict=sample,
                    data_processor=processor,
                    step_id=step_id,
                    log_dir=OUTPUT_DIR,
                    mode=run_mode,
                )

                if run_mode == "gt" and res.get("is_correct"):
                    correct_count += 1

                results.append({"epoch": epoch, **res})

                # Track step accuracy and best-playbook snapshot
                if run_mode == "gt":
                    step = i + 1
                    step_acc = correct_count / step if step > 0 else 0.0

                    if step % SNAPSHOT_EVERY_STEPS == 0:
                        print(f"--- Epoch {epoch} | {step}/{total} | Acc: {step_acc:.2%} | Best: {best_accuracy:.2%}")

                    if step >= MIN_STEPS_BEFORE_BEST and step_acc > best_accuracy:
                        best_accuracy = step_acc
                        best_path_epoch = os.path.join(OUTPUT_DIR, f"best_playbook_epoch_{epoch}_step_{step}.json")
                        try:
                            export_playbook_snapshot(ace.db_session, best_path_epoch)
                            export_playbook_snapshot(ace.db_session, BEST_SNAPSHOT_PATH)
                            best_meta = {"epoch": epoch, "step": step, "path": best_path_epoch}
                            print(f"🏆 New BEST playbook @ Epoch {epoch} Step {step} | Acc={best_accuracy:.2%} | Snapshot={best_path_epoch}")
                        except Exception as e:
                            print(f"⚠️ Failed to export best snapshot: {e}")

            except Exception as e:
                print(f"❌ Lỗi ở sample {i} (epoch {epoch}): {e}")

        if run_mode == "gt":
            epoch_acc = correct_count / total if total > 0 else 0.0
            print(f"✅ EPOCH {epoch} DONE | Accuracy: {epoch_acc:.2%} | Best-so-far: {best_accuracy:.2%}")

    # Ghi đè log report    
    with open(os.path.join(OUTPUT_DIR, "v5_1_results.jsonl"), "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
            
    if run_mode == "gt" and best_meta["path"]:
        print(f"\n🏁 HOÀN TẤT V5.1 RUN | BEST Accuracy: {best_accuracy:.2%} @ Epoch {best_meta['epoch']} Step {best_meta['step']}")
        print(f"    Best snapshot (run): {best_meta['path']}")
        print(f"    Best snapshot (cross-session): {BEST_SNAPSHOT_PATH}")
    else:
        print(f"\n✅ HOÀN TẤT V5.1 RUN | Output: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
