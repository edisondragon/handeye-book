import io, os, sys, time

B = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(B, '_ch22.py')
OUT = os.path.join(B, '_ch22_out.txt')

src = io.open(SRC, encoding='utf-8').read()
t0 = time.time()
buf = io.StringIO()
old = sys.stdout
sys.stdout = buf
code = compile(src, SRC, 'exec')
g = {'__name__': '__main__', '__file__': SRC}
try:
    exec(code, g)
except Exception:
    sys.stdout = old
    text = buf.getvalue()
    io.open(OUT, 'w', encoding='utf-8', newline='\n').write(text)
    sys.stdout.write(text)
    print('')
    print('[RUNNER] FAILED after %d lines' % text.count('\n'))
    raise
finally:
    sys.stdout = old
el = time.time() - t0

text = buf.getvalue()
io.open(OUT, 'w', encoding='utf-8', newline='\n').write(text)
sys.stdout.write(text)
print('')
print('[RUNNER] elapsed %.2f s , stdout lines %d , chars %d'
      % (el, text.count('\n'), len(text)))
