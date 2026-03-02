
import os
import json
import glob
import re
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from pathlib import Path

# --- CONFIG ---
LOG_DIR = r"logs/phase4_batch_run/detailed_llm_logs"
OUTPUT_IMAGE = "logs/phase4_batch_run/batch_metrics_visualization.png"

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

def parse_logs(log_dir):
    data = []
    
    # Get all JSON files
    files = glob.glob(os.path.join(log_dir, "*.json"))
    
    # Group by Sample ID
    # Pattern: {agent}_train_e_1_s_{sample_id}_{step}_...
    sample_groups = {}
    
    for f in files:
        filename = os.path.basename(f)
        try:
            # Extract Sample ID using regex
            match = re.search(r"s_(\d+)_", filename)
            if not match: continue
            
            sample_id = int(match.group(1))
            if sample_id not in sample_groups:
                sample_groups[sample_id] = {
                    "files": [], 
                    "initial_correct": False, 
                    "gen_initial_prompt_tokens": 0
                }
            
            sample_groups[sample_id]["files"].append(f)
            
            # Check for Initial Correctness (Reflector log)
            if "reflect_on_correct" in filename:
                sample_groups[sample_id]["initial_correct"] = True
                
            # Capture Context Size (from Generator Initial)
            if "generator" in filename and "gen_initial" in filename:
                with open(f, 'r', encoding='utf-8') as jf:
                    jdata = json.load(jf)
                    sample_groups[sample_id]["gen_initial_prompt_tokens"] = jdata.get("prompt_num_tokens", 0)

            # Capture Curator edits
            if "curator" in filename:
                sample_groups[sample_id]["has_curation"] = True

            # Tracking recovery & adaptation costs
            if "reflect" in filename or "curator" in filename:
                with open(f, 'r', encoding='utf-8') as jf:
                    jdata = json.load(jf)
                    sample_groups[sample_id]["recovery_input"] = sample_groups[sample_id].get("recovery_input", 0) + jdata.get("prompt_num_tokens", 0)
                    sample_groups[sample_id]["recovery_output"] = sample_groups[sample_id].get("recovery_output", 0) + jdata.get("response_num_tokens", 0)


        except Exception as e:
            print(f"Error parsing {filename}: {e}")
            
    # Calculate Metrics per Sample
    results = []
    
    for sid, group in sorted(sample_groups.items()):
        total_input = 0
        total_output = 0
        
        for f in group["files"]:
            try:
                with open(f, 'r', encoding='utf-8') as jf:
                    jdata = json.load(jf)
                    total_input += jdata.get("prompt_num_tokens", 0)
                    total_output += jdata.get("response_num_tokens", 0)
            except: pass
            
        cost = (total_input * PRICING_BATCH_RUNNER["input"]) + (total_output * PRICING_BATCH_RUNNER["output"])
        
        recovery_cost = (group.get("recovery_input", 0) * PRICING_BATCH_RUNNER["input"]) + (group.get("recovery_output", 0) * PRICING_BATCH_RUNNER["output"])
        context_size = group.get("gen_initial_prompt_tokens", 0)
        has_curation = group.get("has_curation", False)
        
        results.append({
            "Sample_ID": sid,
            "Total_Input_Tokens": total_input,
            "Total_Output_Tokens": total_output,
            "Cost": cost,
            "Initial_Accuracy": 1 if group.get("initial_correct") else 0,
            "Context_Size": context_size,
            "Recovery_Cost": recovery_cost,
            "Has_Curation": 1 if has_curation else 0
        })
        
    df = pd.DataFrame(results)
    
    # Calculate derived metrics
    if not df.empty:
        # Playbook Size Efficiency: Validated Accuracy vs Playbook Size
        df["Playbook_Size_Efficiency"] = df["Initial_Accuracy"].rolling(window=5, min_periods=1).mean() / df["Context_Size"].replace(0, np.nan)
        
        # Context Pollution Rate: Context growth when accuracy doesn't improve
        df["Context_Delta"] = df["Context_Size"].diff().fillna(0)
        df["Accuracy_Delta"] = df["Initial_Accuracy"].rolling(window=5, min_periods=1).mean().diff().fillna(0)
        df["Context_Pollution_Flag"] = (df["Context_Delta"] > 0) & (df["Accuracy_Delta"] <= 0)
        df["CPR"] = df["Context_Pollution_Flag"].rolling(window=5, min_periods=1).mean() # Rate of pollution events locally
        
        # Insight Acceptance Rate: cumulative sum of curations over failed samples
        df["Cumulative_Fails"] = (1 - df["Initial_Accuracy"]).cumsum()
        df["Cumulative_Curations"] = df["Has_Curation"].cumsum()
        df["Insight_Acceptance_Rate"] = df["Cumulative_Curations"] / df["Cumulative_Fails"].replace(0, np.nan)
        
    return df


def plot_metrics(df):
    if df.empty:
        print("No data found!")
        return

    # Calculate Moving Average for Accuracy (Window = 5)
    df["Accuracy_MA"] = df["Initial_Accuracy"].rolling(window=5, min_periods=1).mean()
    
    fig, axes = plt.subplots(3, 2, figsize=(15, 15))
    fig.suptitle('ACE Batch Run Analysis (Phase 4)', fontsize=16)
    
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
    print(df.head())
    plot_metrics(df)
