"""Print final-eval mAP/R1 of every run dir given (last block of '| <Dataset> |' rows in its log)."""
import sys, glob, re
for d in sys.argv[1:]:
    logs = glob.glob(f'{d}/*_grpahTopk*.txt')
    if not logs: continue
    rows = {}
    for line in open(logs[0]):
        m = re.match(r'\| (\S+)\s*\| ([\d.]+)\s*\| [\d.]+\s*\| [\d.]+\s*\| ([\d.]+)', line)
        if m and m.group(1) != 'Dataset': rows[m.group(1)] = (float(m.group(2)), float(m.group(3)))
    avg = sum(v[1] for v in rows.values()) / max(len(rows), 1)
    print(f'{d:32s} ' + '  '.join(f'{k}:{v[1]:.2f}/{v[0]:.2f}' for k, v in rows.items()) + f'  | avg mAP {avg:.2f}')
