import io, os, sys

B = os.path.dirname(os.path.abspath(__file__))

def rd(name):
    p = os.path.join(B, name)
    with io.open(p, encoding='utf-8') as f:
        return f.read()

p1 = rd('_A3_p1.md')
p2 = rd('_A3_p2.md')
p3 = rd('_A3_p3.md')
p4 = rd('_A3_p4.md')

script = rd('_chA3.py')
stdout = rd('_chA3_out.txt')

# 去掉脚本末尾多余空行，保证围栏干净
script = script.rstrip('\n') + '\n'
stdout = stdout.rstrip('\n') + '\n'

assert p4.count('@@A3SCRIPT@@') == 1, p4.count('@@A3SCRIPT@@')
assert p4.count('@@A3STDOUT@@') == 1, p4.count('@@A3STDOUT@@')

p4 = p4.replace('@@A3SCRIPT@@', script)
p4 = p4.replace('@@A3STDOUT@@', stdout)

final = p1.rstrip('\n') + '\n\n' + p2.lstrip('\n').rstrip('\n') + '\n\n' + p3.lstrip('\n').rstrip('\n') + '\n\n' + p4.lstrip('\n')

out = os.path.join(B, 'A3-非线性优化入门.md')
with io.open(out, 'w', encoding='utf-8', newline='\n') as f:
    f.write(final)

print('WROTE', out)
print('BYTES', len(final.encode('utf-8')))
print('LINES', final.count('\n') + 1)
