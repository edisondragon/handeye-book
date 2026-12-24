import io, os

B = os.path.dirname(os.path.abspath(__file__))

def rd(name):
    p = os.path.join(B, name)
    with io.open(p, encoding='utf-8') as f:
        return f.read()

parts = [rd('_A6_p%d.md' % i) for i in (1, 2, 3, 4, 5)]

script = rd('_chA6.py')
stdout = rd('_chA6_out.txt')

# 去掉脚本末尾多余空行，保证围栏干净
script = script.rstrip('\n') + '\n'
stdout = stdout.rstrip('\n') + '\n'

p5 = parts[4]
assert p5.count('@@A6SCRIPT@@') == 1, p5.count('@@A6SCRIPT@@')
assert p5.count('@@A6STDOUT@@') == 1, p5.count('@@A6STDOUT@@')

p5 = p5.replace('@@A6SCRIPT@@', script)
p5 = p5.replace('@@A6STDOUT@@', stdout)
parts[4] = p5

final = parts[0].rstrip('\n')
for p in parts[1:]:
    final += '\n\n' + p.lstrip('\n').rstrip('\n')

out = os.path.join(B, 'A6-工程工具链.md')
with io.open(out, 'w', encoding='utf-8', newline='\n') as f:
    f.write(final)

print('WROTE', out)
print('BYTES', len(final.encode('utf-8')))
print('LINES', final.count('\n') + 1)
