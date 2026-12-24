import io, os

B = os.path.dirname(os.path.abspath(__file__))

def rd(name):
    p = os.path.join(B, name)
    with io.open(p, encoding='utf-8') as f:
        return f.read()

p1 = rd('_A5_p1.md')
p2 = rd('_A5_p2.md')
p3 = rd('_A5_p3.md')
p4 = rd('_A5_p4.md')

script = rd('_chA5.py')
stdout = rd('_chA5_out.txt')

# 去掉脚本末尾多余空行，保证围栏干净
script = script.rstrip('\n') + '\n'
stdout = stdout.rstrip('\n') + '\n'

assert p4.count('@@A5SCRIPT@@') == 1, p4.count('@@A5SCRIPT@@')
assert p4.count('@@A5STDOUT@@') == 1, p4.count('@@A5STDOUT@@')

p4 = p4.replace('@@A5SCRIPT@@', script)
p4 = p4.replace('@@A5STDOUT@@', stdout)

final = p1.rstrip('\n') + '\n\n' + p2.lstrip('\n').rstrip('\n') + '\n\n' + p3.lstrip('\n').rstrip('\n') + '\n\n' + p4.lstrip('\n')

out = os.path.join(B, 'A5-点云与几何拟合.md')
with io.open(out, 'w', encoding='utf-8', newline='\n') as f:
    f.write(final)

print('WROTE', out)
print('BYTES', len(final.encode('utf-8')))
print('LINES', final.count('\n') + 1)
