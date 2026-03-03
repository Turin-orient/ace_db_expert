"""Check accuracy from ground truth in FINER data vs generator responses."""
import json, glob, re

import json, glob, re, os
from pathlib import Path

def _find_latest_log_dir(base="logs"):
    candidates = sorted(
        [d for d in Path(base).iterdir() if d.is_dir()],
        key=lambda d: d.stat().st_mtime,
        reverse=True
    )
    if not candidates:
        raise FileNotFoundError(f"No log directories found under {base}/")
    return candidates[0]

LATEST_LOG_ROOT = _find_latest_log_dir()
log_dir = str(LATEST_LOG_ROOT)
print(f"Reading from: {log_dir}")

detail_dir = os.path.join(log_dir, 'detailed_llm_logs')
# Try to figure out dataset from name, default to finer
DATASET_NAME = "finer"
for part in LATEST_LOG_ROOT.name.split('_'):
    if part in ["finer", "other_dataset"]: # add more as needed
        DATASET_NAME = part
data_file = f'eval/finance/data/{DATASET_NAME}_train_batched_1000_samples.jsonl'


# Load ground truths from dataset
ground_truths = []
with open(data_file, encoding='utf-8') as f:
    for i, line in enumerate(f):
        if i >= 20: break
        d = json.loads(line)
        ground_truths.append(d.get('target', ''))

def norm(s):
    return ','.join(sorted([t.strip() for t in s.split(',') if t.strip()]))

print('=== SAMPLE-BY-SAMPLE RESULTS (FinNER Codex v2, 20 samples) ===')
print()

correct = 0
tokens_list = []
rows = []

for s_idx in range(20):
    gt = ground_truths[s_idx] if s_idx < len(ground_truths) else ''
    logs = sorted(glob.glob(detail_dir + '/generator_train_e_1_s_%d_gen_initial*.json' % s_idx))
    if not logs:
        rows.append((s_idx, '?', 0, 'NO LOG'))
        continue

    d = json.load(open(logs[0], encoding='utf-8', errors='replace'))
    response = d.get('response', '')
    prompt = d.get('prompt', '')
    tokens = d.get('prompt_num_tokens', 0)
    tokens_list.append(tokens)

    # Extract answer
    m = re.search(r'<answer>(.*?)</answer>', response, re.DOTALL | re.IGNORECASE)
    if m:
        ans = m.group(1).strip()
    else:
        lines = [ln.strip() for ln in response.strip().split('\n') if ln.strip()]
        ans = lines[-1] if lines else ''

    is_correct = (norm(ans) == norm(gt))
    if is_correct:
        correct += 1
    rows.append((s_idx, is_correct, tokens, ans))

# Print table
for s_idx, is_correct, tokens, ans in rows:
    marker = '[OK]' if is_correct is True else '[XX]'
    print('%s S%02d tokens=%4d | %s' % (marker, s_idx, tokens, str(ans)[:70]))

print()
print('=== SUMMARY ===')
total = len([r for r in rows if r[1] != '?'])
print('Accuracy : %d/%d = %.1f%%' % (correct, total, 100*correct/max(total,1)))
if tokens_list:
    print('Avg tokens: %d  |  Min: %d  |  Max: %d' % (
        sum(tokens_list)//len(tokens_list), min(tokens_list), max(tokens_list)))

# Check Curator ops
curator_log = log_dir + '/curator_operations_diff.jsonl'
ops = {}
for line in open(curator_log, encoding='utf-8', errors='replace'):
    line = line.strip()
    if not line: continue
    try:
        d = json.loads(line)
        op = d.get('operation', '?').upper()
        ops[op] = ops.get(op, 0) + 1
    except:
        pass
print()
print('Curator operations:', ops)
