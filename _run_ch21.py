# -*- coding: utf-8 -*-
"""跑 _ch21.py，把 stdout 写成 UTF-8 的 _ch21_out.txt，并回显。"""
import io
import os
import subprocess
import sys

B = os.path.dirname(os.path.abspath(__file__))
# 用当前解释器，保证在任何机器上都能跑
PY = sys.executable
env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUTF8='1')
p = subprocess.run([PY, '-W', 'ignore', os.path.join(B, '_ch21.py')],
                   capture_output=True, env=env, cwd=B)
out = p.stdout.decode('utf-8')
err = p.stderr.decode('utf-8')
with io.open(os.path.join(B, '_ch21_out.txt'), 'w', encoding='utf-8', newline='\n') as f:
    f.write(out)
sys.stdout.write(out)
if p.returncode != 0:
    sys.stdout.write('---- STDERR ----' + chr(10))
    sys.stdout.write(err[-4000:])
sys.stdout.write('EXIT = %d , STDOUT 行数 = %d' % (p.returncode, out.rstrip(chr(10)).count(chr(10)) + 1))
