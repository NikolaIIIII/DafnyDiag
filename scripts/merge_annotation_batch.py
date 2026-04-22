"""
将人工核验完的 batch CSV 合并进 dataset/real_annotations.csv。

用法：
  python3 scripts/merge_annotation_batch.py \
    --batch  dataset/annotation_batch_v2.csv \
    --existing dataset/real_annotations.csv \
    --output   dataset/real_annotations.csv   # 直接覆盖，或指定新路径
"""
import argparse, csv, shutil
from pathlib import Path
from collections import Counter

ap = argparse.ArgumentParser()
ap.add_argument("--batch",    required=True)
ap.add_argument("--existing", required=True)
ap.add_argument("--output",   required=True)
ap.add_argument("--skip-pending", action="store_true",
                help="跳过 agreement=pending 的行（人工尚未核验）")
args = ap.parse_args()

with open(args.existing, newline="", encoding="utf-8") as f:
    existing = list(csv.DictReader(f))

with open(args.batch, newline="", encoding="utf-8") as f:
    batch = list(csv.DictReader(f))

# 过滤
if args.skip_pending:
    before = len(batch)
    batch = [r for r in batch if r.get("agreement","") != "pending"]
    print(f"跳过 pending: {before-len(batch)} 条，保留 {len(batch)} 条")

# 检查 manual_diagnosis 是否已填写
unfilled = [r for r in batch if not r.get("manual_diagnosis","").strip()
            or r.get("manual_diagnosis") == "unknown"]
if unfilled:
    print(f"WARNING: {len(unfilled)} 条 manual_diagnosis 为空或 unknown：")
    for r in unfilled[:5]:
        print(f"  id={r['id']} {r['project']}/{r['method_name']}")
    if len(unfilled) > 5:
        print(f"  ... 共 {len(unfilled)} 条")

# 标准化 batch 行（只保留 real_annotations.csv 的列）
target_fields = [
    "id","project","relative_path","method_name","outcome",
    "auto_diagnosis","manual_diagnosis","manual_confidence",
    "agreement","manual_evidence",
]
normalized = []
for r in batch:
    normalized.append({f: r.get(f,"") for f in target_fields})

merged = existing + normalized

# 写出
Path(args.output).parent.mkdir(parents=True, exist_ok=True)
if args.output == args.existing:
    shutil.copy2(args.existing, args.existing + ".bak")
    print(f"备份原文件 → {args.existing}.bak")

with open(args.output, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=target_fields)
    w.writeheader()
    w.writerows(merged)

print(f"\n合并完成: {len(existing)} + {len(normalized)} = {len(merged)} 条")
print(f"输出: {args.output}")

cat_dist = Counter(r["manual_diagnosis"] for r in merged if r.get("manual_diagnosis"))
print(f"\n最终类别分布:")
for cat, n in cat_dist.most_common():
    print(f"  {cat}: {n}")
