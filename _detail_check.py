# -*- coding: utf-8 -*-
"""单独给一章做细检：围栏配对、$、H1、小节、停想题、小算题、占位符。"""
import io
import re
import sys

path = sys.argv[1]
t = io.open(path, encoding='utf-8').read()
lines = t.split('\n')

# 逐行扫围栏
opens, closes, inside = 0, 0, False
body, clean = [], True
for i, l in enumerate(lines):
    st = l.strip()
    if st.startswith('```'):
        if inside:
            closes += 1
        else:
            opens += 1
        inside = not inside
        continue
    if not inside:
        body.append(l)
if inside:
    clean = False

print('文件            =', path.split('\\')[-1])
print('总行数          =', len(lines))
print('围栏开/闭       = %d / %d  闭合=%s' % (opens, closes, clean))
print('H1 个数         =', len([l for l in body if re.match(r'^# \S', l)]))
print('H1 文本         =', [l[2:50] for l in body if re.match(r'^# \S', l)])
secs = re.findall(r'^## (?:(A\d+)|(\d+))\.(\d+)\s', '\n'.join(body), re.M)
print('A4.x 小节       =', [c for a, b, c in secs] if any(a for a, b, c in secs) else [])
print('章节前缀        =', sorted(set(a or b for a, b, c in secs)))
print('NN.x 小节       =', [c for a, b, c in secs])
print('[小算题] 个数   =', t.count('[小算题]'))
nums = [int(m) for m in re.findall(r'停下来想一下 #(\d+)', t)]
print('停下来想一下    =', nums)
print('正文 $ 行数     =', sum(1 for l in body if '$' in l))
print('残留 @@         =', len(re.findall(r'@@', t)))
print('LaTeX 反斜杠    =', len(re.findall(r'\\frac|\\sum|\\sigma|\\times', '\n'.join(body))))
print('[PASS] 标记     =', '[PASS]' in t)
print('上一章/下一章   =', len(re.findall(r'\*\*上一章\*\*', t)), '/', len(re.findall(r'\*\*下一章\*\*', t)))
