import io, os

B = os.path.dirname(os.path.abspath(__file__))


def rd(name):
    p = os.path.join(B, name)
    with io.open(p, encoding='utf-8') as f:
        return f.read()


parts = [rd('_22_p%d.md' % i) for i in (1, 2, 3, 4, 5)]

script = rd('_ch22.py').rstrip('\n') + '\n'
stdout = rd('_ch22_out.txt').rstrip('\n') + '\n'

# 围栏内容里绝不能出现三个反引号，否则会把 markdown 围栏提前关掉
assert '```' not in script, 'script contains a triple backtick'
assert '```' not in stdout, 'stdout contains a triple backtick'

p5 = parts[4]
assert p5.count('@@CH22SCRIPT@@') == 1, p5.count('@@CH22SCRIPT@@')
assert p5.count('@@CH22STDOUT@@') == 1, p5.count('@@CH22STDOUT@@')

p5 = p5.replace('@@CH22SCRIPT@@', script)
p5 = p5.replace('@@CH22STDOUT@@', stdout)
parts[4] = p5

final = parts[0].rstrip('\n')
for p in parts[1:]:
    final += '\n\n' + p.lstrip('\n').rstrip('\n')
final += '\n'

out = os.path.join(B, '22-项目四-视觉引导抓取.md')
with io.open(out, 'w', encoding='utf-8', newline='\n') as f:
    f.write(final)

print('WROTE', out)
print('BYTES', len(final.encode('utf-8')))
print('LINES', final.count('\n') + 1)
print('DOLLAR', final.count('$'))
print('BACKSLASH', final.count('\\'))
print('ATAT', final.count('@@'))
print('FENCES', final.count('```'), 'even' if final.count('```') % 2 == 0 else 'ODD')
