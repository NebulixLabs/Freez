import json, math, os

print("=== FREEZE INTELLIGENCE SCALING ===")
fr = json.load(open('results/freeze_scale/freeze_scale_results.json'))
for tag, m in sorted(fr['results'].items(), key=lambda x: x[1]['corpus_tokens']):
    ct = m['corpus_tokens']
    tfp = m['corpus_tokens_per_freeze_param']
    og = m['oracle_gain_pct']
    st = m.get('slices_trained', 0)
    tot = m.get('slices_total', 0)
    smart = 'YES' if og >= 0.5 else 'no'
    print(f"  {ct:>9,} tok  tok/FrzPrm={tfp:.3f}  oracle_gain={og:.2f}%  slices={st}/{tot}  {smart}")

print()
print("=== BENCHMARKS ===")
bench = {}
for name in sorted(os.listdir('results/bench')):
    p = os.path.join('results/bench', name, 'bench_results.json')
    if os.path.exists(p):
        b = json.load(open(p))
        bench[name] = b

tasks = ['wikitext', 'piqa', 'hellaswag', 'arceasy', 'winogrande', 'openbookqa']
header = f"{'Model':22s} {'N':>8}"
for t in tasks:
    header += f"  {t[:7]:>7}"
print(header)
for name, b in sorted(bench.items(), key=lambda x: x[1].get('params', 0)):
    N = b.get('params', '?')
    tsk = b.get('tasks', {})
    row = f"{name:22s} {str(N):>8}"
    for t in tasks:
        v = tsk.get(t, {})
        val = v.get('acc', v.get('bits_per_byte'))
        row += f"  {val:.3f}" if isinstance(val, float) else "      -"
    print(row)
