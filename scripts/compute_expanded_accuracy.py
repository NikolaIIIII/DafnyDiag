#!/usr/bin/env python3
"""
计算扩展后的诊断准确率（n=53 + n_new = n_combined）
用法: python3 scripts/compute_expanded_accuracy.py
"""
import csv, math, json

def wilson_ci(k, n, z=1.96):
    if n == 0: return (0, 0)
    p = k / n
    lo = (p + z*z/(2*n) - z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))) / (1 + z*z/n)
    hi = (p + z*z/(2*n) + z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))) / (1 + z*z/n)
    return round(lo*100, 1), round(hi*100, 1)

# 原始 53-sample 结果（固定）
n53, k53 = 53, 48

# 读取新标注结果
new_rows = list(csv.DictReader(open('results/dafny_libraries_blind_annotation.csv')))
labeled = [r for r in new_rows if r['manual_diagnosis'].strip() and r['manual_diagnosis'] != 'unknown']

# 需要 auto_diagnosis 来做对比 — 从 repair audit 取
audit = {r['id']: r for r in csv.DictReader(open('results/rq2_timeouts_per_sample_audit.csv'))}

correct_new = 0
total_new = 0
per_cat = {}
for r in labeled:
    manual = r['manual_diagnosis'].strip()
    row_id = r['id']
    auto = audit[row_id]['auto_diagnosis'] if row_id in audit else ''
    is_correct = (manual == auto)
    correct_new += int(is_correct)
    total_new += 1
    if manual not in per_cat: per_cat[manual] = {'n': 0, 'tp': 0}
    per_cat[manual]['n'] += 1
    per_cat[manual]['tp'] += int(is_correct)
    if not is_correct:
        mname = r['method_name']
        print(f'  WRONG: id={row_id} method={mname} | human={manual} | auto={auto}')

print()
print(f'新标注样本准确率: {correct_new}/{total_new} = {correct_new/total_new*100:.1f}%  CI={wilson_ci(correct_new, total_new)}')
print()
k_combined = k53 + correct_new
n_combined = n53 + total_new
print(f'合并准确率: {k_combined}/{n_combined} = {k_combined/n_combined*100:.1f}%  CI={wilson_ci(k_combined, n_combined)}')
print()
print('新样本各类别准确率:')
for cat, v in sorted(per_cat.items()):
    r = v['tp']/v['n']*100 if v['n'] > 0 else 0
    print(f'  {cat:30s}: {v["tp"]}/{v["n"]} = {r:.0f}%')

result = {
    'n53': n53, 'k53': k53,
    'n_new': total_new, 'k_new': correct_new,
    'n_combined': n_combined, 'k_combined': k_combined,
    'acc_new': round(correct_new/total_new*100, 1) if total_new > 0 else None,
    'acc_combined': round(k_combined/n_combined*100, 1),
    'ci_combined': wilson_ci(k_combined, n_combined),
}
json.dump(result, open('results/expanded_accuracy_result.json', 'w'), indent=2)
print()
print('结果已保存到 results/expanded_accuracy_result.json')
