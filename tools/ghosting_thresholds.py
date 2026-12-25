"""Writes tests/baselines/ghosting_thresholds.txt from a suite log's "thresholds' key" lines (decision 0098):
each figure times 1.25, plus a small absolute floor so a near-zero figure isn't a hair trigger.
python tools/ghosting_thresholds.py <suite log> tests/baselines/ghosting_thresholds.txt, from a run of the suite in release
(vcpt_gpu_tests --no-skip "-tc=ghosting:*" "-tce=*(measurement)*"), whose checked cases print their figures first."""
import re
import sys
from pathlib import Path

SCALE = 1.25
FLOORS = {'frame_mean_max': 0.002, 'frame_p99_max': 0.01, 'trail1_max': 0.01, 'trail2_max': 0.01,
          'trail4_max': 0.01, 'trail8_max': 0.01, 'settling_max': 2.0, 'brightness_abs_max': 0.005}
pattern = re.compile(r"thresholds' key (\w+): frame ([\d.]+), p99 ([\d.]+), trail ([\d.]+)/([\d.]+)/([\d.]+)/([\d.]+), "
                     r"settling (\S+), brightness ([\d.]+)")
lines = ['# The ghosting suite\'s thresholds (M8 step 11; decision 0098): "key.metric value", measured at 1440p in',
         '# release on the RTX 4060 Ti, each figure times 1.25 plus a small floor (decision 0098). A key is the',
         '# scenario\'s name with everything but letters and digits as "_". Change a value only with a decision record.',
         '']
seen = set()
for line in Path(sys.argv[1]).read_text(encoding='utf-8', errors='replace').splitlines():
    m = pattern.search(line)
    if not m or m.group(1) in seen:
        continue
    key = m.group(1)
    seen.add(key)
    figures = {'frame_mean_max': float(m.group(2)), 'frame_p99_max': float(m.group(3)),
               'trail1_max': float(m.group(4)), 'trail2_max': float(m.group(5)), 'trail4_max': float(m.group(6)),
               'trail8_max': float(m.group(7)), 'brightness_abs_max': float(m.group(9))}
    if m.group(8) != '-':
        figures['settling_max'] = float(m.group(8))
    lines.append(f'# {key}: measured ' + ', '.join(f'{k} {v:g}' for k, v in figures.items()))
    for metric, value in figures.items():
        bound = max(value * SCALE, value + FLOORS[metric])
        if metric == 'settling_max':
            bound = float(int(bound + 0.999))
        lines.append(f'{key}.{metric} {bound:.4f}' if metric != 'settling_max' else f'{key}.{metric} {bound:.0f}')
    lines.append('')
Path(sys.argv[2]).write_text('\n'.join(lines), encoding='utf-8')
print(f'{len(seen)} scenarios')
