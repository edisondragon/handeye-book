# -*- coding: utf-8 -*-
"""验证工具：从一章 markdown 里抠出【最后一个】 ```python 围栏，重跑，
并和正文『跑完你应该看到的数』里的输出逐字比对（STDOUT-MATCH）。

用法：python _extract_check.py <章节.md> [--skip-timing]

--skip-timing：把「随机器变化」的行（墙钟计时、以及由它算出的比值）
归一成 <TIMING> 再比对。只对含计时输出的章节（如 A6）使用；
不带这个开关时行为与以前完全一致（严格逐行）。
"""
import os
import re
import subprocess
import sys

# 用当前解释器，保证在任何机器上都能跑
PY = sys.executable

# 计时行：`= 0.006272 s ...`，以及由计时算出的比值行 `闭式/通用 = 1.43`
VOLATILE_PAT = re.compile(r'\d+\.\d+\s*s\b|闭式/通用')


def normalize(line, skip_timing):
    if skip_timing and VOLATILE_PAT.search(line):
        return '<TIMING>'
    return line


def last_python_block(text):
    """返回最后一个 ```python 围栏的内容。"""
    lines = text.split('\n')
    opens = [i for i, l in enumerate(lines) if l.strip() == '```python']
    if not opens:
        return None
    o = opens[-1]
    for i in range(o + 1, len(lines)):
        if lines[i].strip() == '```':
            return '\n'.join(lines[o + 1:i])
    return None


def expected_stdout(text):
    """返回『跑完你应该看到的数（定心值）』后面那个 ``` 块的内容。"""
    lines = text.split('\n')
    start = None
    for i, l in enumerate(lines):
        if '跑完你应该看到的数' in l:
            start = i
            break
    if start is None:
        return None
    o = None
    for i in range(start, len(lines)):
        if lines[i].strip() == '```':
            o = i
            break
    if o is None:
        return None
    for i in range(o + 1, len(lines)):
        if lines[i].strip() == '```':
            return '\n'.join(lines[o + 1:i])
    return None


def main():
    path = sys.argv[1]
    skip_timing = '--skip-timing' in sys.argv[2:]
    book = os.path.dirname(os.path.abspath(path))
    text = open(path, encoding='utf-8').read()

    code = last_python_block(text)
    if code is None:
        print('[FAIL] 没找到 python 围栏')
        return 1
    exe = os.path.join(book, '_extracted.py')
    with open(exe, 'w', encoding='utf-8') as f:
        f.write(code + '\n')
    print('抠出脚本 %d 行 -> %s' % (len(code.split('\n')), os.path.basename(exe)))

    env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUTF8='1')
    p = subprocess.run([PY, '-W', 'ignore', exe], capture_output=True, env=env)
    got = p.stdout.decode('utf-8')
    print('EXIT = %d' % p.returncode)
    if p.returncode != 0:
        print(p.stderr.decode('utf-8')[-2000:])
        return 1

    exp = expected_stdout(text)
    if exp is None:
        print('[WARN] 正文里没有『跑完你应该看到的数』代码块，跳过比对')
        return 0

    got_n = [normalize(l.rstrip(), skip_timing) for l in got.rstrip('\n').split('\n')]
    exp_n = [normalize(l.rstrip(), skip_timing) for l in exp.rstrip('\n').split('\n')]
    if skip_timing:
        n_vol = sum(1 for a, b in zip(exp_n, got_n) if a == '<TIMING>' == b)
        print('（--skip-timing：已归一 %d 行计时输出）' % n_vol)
    if got_n == exp_n:
        print('[STDOUT-MATCH] 正文输出与实际输出逐行一致，共 %d 行' % len(got_n))
        return 0
    print('[STDOUT-DIFF] 正文 %d 行，实际 %d 行' % (len(exp_n), len(got_n)))
    for i in range(max(len(exp_n), len(got_n))):
        a = exp_n[i] if i < len(exp_n) else '<缺失>'
        b = got_n[i] if i < len(got_n) else '<缺失>'
        if a != b:
            print('  第 %d 行不同：' % (i + 1))
            print('    正文：%s' % a)
            print('    实际：%s' % b)
            break
    return 1


if __name__ == '__main__':
    sys.exit(main())
