# -*- coding: utf-8 -*-
"""全书终检：所有 md 文件（含 README）的内部链接是否都存在；
并统计全书规模。"""
import io
import os
import re

B = os.path.dirname(os.path.abspath(__file__))
LINK = re.compile(r'\]\(([^)\s]+\.md)\)')

files = sorted(f for f in os.listdir(B)
               if f.endswith('.md') and not f.startswith('_'))

bad = []
total_bytes = 0
total_lines = 0
total_fence = 0
total_dollar = 0
total_atat = 0
for f in files:
    t = io.open(os.path.join(B, f), encoding='utf-8').read()
    total_bytes += len(t.encode('utf-8'))
    total_lines += t.count('\n') + 1
    total_fence += t.count('```')
    # 围栏【之外】才检查 $ 与 占位符：围栏内是代码/ASCII 画，
    # 出现 $ 和 @@ 都是合法的（比如 A2 的位运算示意图）。
    infence = False
    for ln in t.split('\n'):
        if ln.strip().startswith('```'):
            infence = not infence
            continue
        if infence:
            continue
        # 行内代码（`...`）里出现 $ 和 @@ 也是合法的：
        # README 要说明「不要用 $」，A2 要引用 ASCII 画里的 @@。
        ln = re.sub(r'`[^`]*`', '', ln)
        total_dollar += ln.count('$')
        total_atat += ln.count('@@')
    for m in LINK.finditer(t):
        tgt = m.group(1)
        if tgt.startswith('http'):
            continue
        if not os.path.exists(os.path.join(B, tgt)):
            bad.append((f, tgt))

print('文件数        = %d' % len(files))
print('总字节        = %d' % total_bytes)
print('总行数        = %d' % total_lines)
print('围栏总数      = %d (%s)' % (total_fence, 'even' if total_fence % 2 == 0 else 'ODD'))
print('$ 总数        = %d' % total_dollar)
print('@@ 残留       = %d' % total_atat)
print('坏链          = %d' % len(bad))
for f, t in bad:
    print('    %s -> %s' % (f, t))
print('[OK] 全书终检通过' if not bad and total_dollar == 0 and total_atat == 0
      and total_fence % 2 == 0 else '[FAIL] 全书终检发现问题')
