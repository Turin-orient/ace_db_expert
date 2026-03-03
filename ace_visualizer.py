
import os
import json
import glob
import re
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from pathlib import Path

# --- CONFIG: Auto-detect latest log directory ---
def _find_latest_log_dir(base="logs"):
    """Return the most recently modified logs/phase*/  directory."""
    candidates = sorted(
        [d for d in Path(base).iterdir() if d.is_dir()],
        key=lambda d: d.stat().st_mtime,
        reverse=True
    )
    if not candidates:
        raise FileNotFoundError(f"No log directories found under {base}/")
    return candidates[0]

LATEST_LOG_ROOT = _find_latest_log_dir()
LOG_DIR        = str(LATEST_LOG_ROOT / "detailed_llm_logs")
OUTPUT_IMAGE   = str(LATEST_LOG_ROOT / "batch_metrics_visualization.png")
USAGE_LOG_PATH = str(LATEST_LOG_ROOT / "usage_log.jsonl")
print(f"[Visualizer] Reading from: {LATEST_LOG_ROOT}")

# Pricing (Azure OpenAI)
PRICING = {
    "input": 5.00 / 1_000_000,   # $5 per 1M (gpt-4o estimated) or User provided
    "output": 15.00 / 1_000_000  # $15 per 1M
}
# Note: User used gpt-5-mini pricing in batch runner: input 0.25, output 2.00
# Let's use the same pricing as ace_batch_runner.py for consistency
PRICING_BATCH_RUNNER = {
    "input": 0.25 / 1_000_000,
    "output": 2.00 / 1_000_000
}

def _load_accuracy_from_responses(log_dir, data_file="eval/finance/data/finer_train_batched_1000_samples.jsonl"):
    """
    Compute accuracy by comparing generator LLM responses to FINER ground truth.
    Returns dict: {sample_id (int) -> is_correct (bool)}
    """
    accuracy_map = {}

    # Load ground truths from dataset
    ground_truths = {}
    if Path(data_file).exists():
        with open(data_file, encoding='utf-8') as f:
            for i, line in enumerate(f):
                try:
                    d = json.loads(line)
                    ground_truths[i] = d.get('target', '')
                except: pass

    def norm(s):
        return ','.join(sorted([t.strip() for t in s.split(',') if t.strip()]))

    # Find generator initial logs and extract answers
    pattern = os.path.join(log_dir, "generator_train_e_*_gen_initial*.json")
    for fpath in glob.glob(pattern):
        m = re.search(r's_(\d+)_gen_initial', os.path.basename(fpath))
        if not m: continue
        sid = int(m.group(1))
        try:
            with open(fpath, encoding='utf-8', errors='replace') as jf:
                d = json.load(jf)
            response = d.get('response', '')
            # Extract answer (<answer> tags or last non-empty line)
            ans_m = re.search(r'<answer>(.*?)</answer>', response, re.DOTALL | re.IGNORECASE)
            if ans_m:
                ans = ans_m.group(1).strip()
            else:
                lines = [l.strip() for l in response.strip().split('\n') if l.strip()]
                ans = lines[-1] if lines else ''
            gt = ground_truths.get(sid, '')
            accuracy_map[sid] = (norm(ans) == norm(gt)) if gt else False
        except Exception as e:
            pass

    print(f"[Visualizer] Computed accuracy for {len(accuracy_map)} samples from generator responses")
    correct = sum(1 for v in accuracy_map.values() if v)
    total = len(accuracy_map)
    print(f"[Visualizer] Accuracy: {correct}/{total} = {100*correct/max(total,1):.1f}%")
    return accuracy_map


def parse_logs(log_dir):
    """Parse LLM log files and compute accuracy from generator responses vs ground truth."""

    # ── 1. Compute accuracy from generator responses vs FINER dataset ──────────
    accuracy_map = _load_accuracy_from_responses(log_dir)

    # ── 2. Group LLM log files by sample ID ───────────────────────────────────
    files = glob.glob(os.path.join(log_dir, "*.json"))
    sample_groups = {}

    for f in files:
        filename = os.path.basename(f)
        try:
            match = re.search(r"s_(\d+)_", filename)
            if not match: continue
            sample_id = int(match.group(1))
            g = sample_groups.setdefault(sample_id, {
                "files": [], "gen_initial_prompt_tokens": 0,
                "recovery_input": 0, "recovery_output": 0, "has_curation": False
            })
            g["files"].append(f)

            if "generator" in filename and "gen_initial" in filename:
                with open(f, encoding='utf-8', errors='replace') as jf:
                    jdata = json.load(jf)
                    g["gen_initial_prompt_tokens"] = jdata.get("prompt_num_tokens", 0)

            if "curator" in filename:
                g["has_curation"] = True

            if "reflect" in filename or "curator" in filename:
                with open(f, encoding='utf-8', errors='replace') as jf:
                    jdata = json.load(jf)
                    g["recovery_input"]  += jdata.get("prompt_num_tokens", 0)
                    g["recovery_output"] += jdata.get("response_num_tokens", 0)

        except Exception as e:
            print(f"Error parsing {filename}: {e}")

    # ── 3. Aggregate per-sample metrics ───────────────────────────────────────
    results = []
    for sid, group in sorted(sample_groups.items()):
        total_input = total_output = 0
        for f in group["files"]:
            try:
                with open(f, encoding='utf-8', errors='replace') as jf:
                    jdata = json.load(jf)
                    total_input  += jdata.get("prompt_num_tokens", 0)
                    total_output += jdata.get("response_num_tokens", 0)
            except: pass

        cost          = total_input  * PRICING_BATCH_RUNNER["input"]  + total_output * PRICING_BATCH_RUNNER["output"]
        recovery_cost = group["recovery_input"] * PRICING_BATCH_RUNNER["input"] + group["recovery_output"] * PRICING_BATCH_RUNNER["output"]
        is_correct    = accuracy_map.get(sid, False)

        results.append({
            "Sample_ID":           sid,
            "Total_Input_Tokens":  total_input,
            "Total_Output_Tokens": total_output,
            "Cost":                cost,
            "Initial_Accuracy":    1 if is_correct else 0,
            "Context_Size":        group["gen_initial_prompt_tokens"],
            "Recovery_Cost":       recovery_cost,
            "Has_Curation":        1 if group["has_curation"] else 0,
        })

    df = pd.DataFrame(results)

    if not df.empty:
        df["Playbook_Size_Efficiency"] = (
            df["Initial_Accuracy"].rolling(5, min_periods=1).mean()
            / df["Context_Size"].replace(0, np.nan)
        )
        df["Context_Delta"]         = df["Context_Size"].diff().fillna(0)
        df["Accuracy_Delta"]        = df["Initial_Accuracy"].rolling(5, min_periods=1).mean().diff().fillna(0)
        df["Context_Pollution_Flag"]= (df["Context_Delta"] > 0) & (df["Accuracy_Delta"] <= 0)
        df["CPR"]                   = df["Context_Pollution_Flag"].rolling(5, min_periods=1).mean()
        df["Cumulative_Fails"]      = (1 - df["Initial_Accuracy"]).cumsum()
        df["Cumulative_Curations"]  = df["Has_Curation"].cumsum()
        df["Insight_Acceptance_Rate"] = df["Cumulative_Curations"] / df["Cumulative_Fails"].replace(0, np.nan)

    return df




def plot_metrics(df):
    if df.empty:
        print("No data found!")
        return

    # Calculate Moving Average for Accuracy (Window = 5)
    df["Accuracy_MA"] = df["Initial_Accuracy"].rolling(window=5, min_periods=1).mean()
    
    fig, axes = plt.subplots(3, 2, figsize=(15, 15))
    phase_name = LATEST_LOG_ROOT.name
    total = len(df)
    correct = int(df['Initial_Accuracy'].sum())
    acc_pct = 100 * correct / max(total, 1)
    fig.suptitle(f'FinNER Codex v2 — {phase_name}  |  Accuracy: {correct}/{total} ({acc_pct:.1f}%)', fontsize=14)
    
    # 1. Context Growth & Playbook Size Efficiency
    ax1 = axes[0, 0]
    ax1.plot(df["Sample_ID"], df["Context_Size"], marker='o', color='purple', alpha=0.6, label='Context Size')
    ax1.set_title('Context Size & Playbook Size Efficiency', fontsize=12)
    ax1.set_xlabel('Sample ID')
    ax1.set_ylabel('Tokens')
    ax1_twin = ax1.twinx()
    if "Playbook_Size_Efficiency" in df.columns:
        ax1_twin.plot(df["Sample_ID"], df["Playbook_Size_Efficiency"], marker='x', color='blue', alpha=0.5, label='Efficiency')
        ax1_twin.set_ylabel('Efficiency (Accuracy/Token)')
    
    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_twin.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels + labels2, loc='upper left')
    ax1.grid(True, linestyle='--', alpha=0.6)
    
    # 2. Total Tokens & Error Recovery Cost (Adaptation Latency)
    ax2 = axes[0, 1]
    ax2.bar(df["Sample_ID"], df["Total_Input_Tokens"], label="Total Input", alpha=0.7)
    ax2.bar(df["Sample_ID"], df["Total_Output_Tokens"], bottom=df["Total_Input_Tokens"], label="Total Output", alpha=0.7)
    ax2.set_title('Token Usage & Error Recovery (Adaptation) Cost', fontsize=12)
    ax2.set_xlabel('Sample ID')
    ax2.set_ylabel('Tokens')
    
    ax2_twin = ax2.twinx()
    ax2_twin.plot(df["Sample_ID"], df["Recovery_Cost"], color='red', marker='D', markersize=4, label="Recovery Cost ($)")
    ax2_twin.set_ylabel('Cost ($)')
    
    lines, labels = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(lines + lines2, labels + labels2, loc='upper left')
    ax2.grid(True, linestyle='--', alpha=0.6)
    
    # 3. Validation Accuracy
    ax3 = axes[1, 0]
    colors = ['red' if x==0 else 'blue' for x in df["Initial_Accuracy"]]
    ax3.scatter(df["Sample_ID"], df["Initial_Accuracy"], c=colors, alpha=0.5, label='Raw Result')
    ax3.plot(df["Sample_ID"], df["Accuracy_MA"], color='orange', linewidth=2, label='Moving Avg (5)')
    ax3.set_title('Validation Accuracy (Exact Match)', fontsize=12)
    ax3.set_xlabel('Sample ID')
    ax3.set_ylabel('Accuracy (1=Pass, 0=Fail)')
    ax3.legend()
    ax3.grid(True, linestyle='--', alpha=0.6)
    
    # 4. Context Pollution Rate (CPR)
    ax4 = axes[1, 1]
    if "CPR" in df.columns:
        ax4.plot(df["Sample_ID"], df["CPR"], color='brown', marker='s', label='Pollution Rate (5-window)')
    ax4.set_title('Context Pollution Rate (CPR)', fontsize=12)
    ax4.set_xlabel('Sample ID')
    ax4.set_ylabel('Pollution Rate')
    ax4.legend()
    ax4.grid(True, linestyle='--', alpha=0.6)
    
    # 5. Insight Acceptance Rate
    ax5 = axes[2, 0]
    if "Insight_Acceptance_Rate" in df.columns:
        ax5.plot(df["Sample_ID"], df["Insight_Acceptance_Rate"], color='teal', linewidth=2)
    ax5.set_title('Insight Acceptance Rate (Cumulative)', fontsize=12)
    ax5.set_xlabel('Sample ID')
    ax5.set_ylabel('Acceptance Rate')
    ax5.grid(True, linestyle='--', alpha=0.6)
    
    # 6. Cost per Sample (Token Cost per Update)
    ax6 = axes[2, 1]
    ax6.plot(df["Sample_ID"], df["Cost"], marker='s', color='green', linestyle='-', label='Total Cost')
    # Filter only costs where curation happened for "Token Cost per Update"
    curation_costs = df[df["Has_Curation"] == 1]
    ax6.scatter(curation_costs["Sample_ID"], curation_costs["Cost"], color='gold', zorder=5, label='Update Occurred')
    ax6.set_title('Total Cost & Token Cost per Update ($USD)', fontsize=12)
    ax6.set_xlabel('Sample ID')
    ax6.set_ylabel('Cost ($)')
    ax6.legend()
    ax6.grid(True, linestyle='--', alpha=0.6)
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(OUTPUT_IMAGE)
    print(f"Visualization saved to {OUTPUT_IMAGE}")

if __name__ == "__main__":
    print("running...")
    df = parse_logs(LOG_DIR)
    print(df[["Sample_ID","Initial_Accuracy","Context_Size","Cost","CPR"]].to_string())
    acc = df['Initial_Accuracy'].mean() * 100
    print(f"\nOverall Accuracy : {acc:.1f}%")
    print(f"Avg tokens/call  : {int(df['Context_Size'].mean())}")
    print(f"Total cost       : ${df['Cost'].sum():.4f}")
    plot_metrics(df)
