# -*- coding: utf-8 -*-
"""对 handeye-book 里每一章做结构体检：不执行脚本，只查文件结构。

先剥掉 ``` 围栏内部的内容，再统计，否则 Python 注释 # 会被算成 H1、
代码里的 `## ` 会被算成小节。

检查项：
  1. H1 标题恰好 1 个
  2. 编号小节 ## NN.x：第二段编号必须连续 1..k
  3. ``` 围栏总数是偶数
  4. [小算题] 个数
  5. 页脚「上一章 / 下一章」存在，且指向的 .md 真的存在
  6. 残留 @@PART / @@SCRIPT 占位符
  7. 违规 LaTeX：正文出现 $（公式必须放代码块）
  8. 含 [PASS] 结尾标记
"""
import os
import re
import sys

BOOK = os.path.dirname(os.path.abspath(__file__))


def strip_fences(lines):
    """返回 (正文行列表, 是否所有围栏都成对)。"""
    out, inside = [], False
    for l in lines:
        if l.strip().startswith('```'):
            inside = not inside
            continue
        if not inside:
            out.append(l)
    return out, (not inside)


def check(path, is_first=False, is_last=False):
    with open(path, encoding='utf-8') as f:
        text = f.read()
    lines = text.split('\n')
    body, closed = strip_fences(lines)

    h1 = [l for l in body if re.match(r'^# \S', l)]
    secs = re.findall(r'^## ([0-9A-F]+)\.(\d+)\s', '\n'.join(body), re.M)
    a = [x for x, _ in secs]
    b = [int(y) for _, y in secs]
    same = len(set(a)) <= 1
    # 允许两种起编：## N.0（带本章导读）或 ## N.1
    cont = bool(b) and b in (list(range(1, len(b) + 1)),
                             list(range(0, len(b))))

    fences = sum(1 for l in lines if l.strip().startswith('```'))
    prev = re.search(r'\*\*上一章\*\*[^\n]*', text)
    nxt = re.search(r'\*\*下一章\*\*[^\n]*', text)
    missing = []
    for m in (prev, nxt):
        if m:
            for tgt in re.findall(r'\[[^\]]*\]\(([^)]+\.md)\)', m.group(0)):
                if not os.path.exists(os.path.join(BOOK, tgt)):
                    missing.append(tgt)

    return {
        'file': os.path.basename(path),
        'lines': len(lines),
        'h1': len(h1),
        'h1_text': h1[0][2:40] if h1 else '(无)',
        'secs': len(secs),
        'sec_prefix': a[0] if same and a else '?',
        'sec_cont': cont,
        'fence_even': fences % 2 == 0 and closed,
        'xiaosuan': text.count('[小算题]'),
        'footer': bool(prev) and bool(nxt),
        'footer_ok': (bool(prev) and bool(nxt))
                     or (is_first and bool(nxt) and not prev)
                     or (is_last and bool(prev) and not nxt)
                     or (bool(prev) and not nxt and '全书完' in text),
        'has_prev': bool(prev),
        'has_next': bool(nxt),
        'bad_link': ','.join(missing),
        'placeholder': len(re.findall(r'@@(?:SCRIPT|OUT|PART|BODY|STDOUT)[0-9]*@@', text)),
        'dollar': sum(1 for l in body if '$' in l),
        'pass_mark': '[PASS]' in text,
    }


def main():
    files = sorted(f for f in os.listdir(BOOK) if re.match(r'^([A-F]\d|\d\d)-.*\.md$', f))
    print('共 %d 个章节文件' % len(files))
    print('')
    print('%-30s %5s %3s %4s %5s %6s %3s %5s %5s %6s %4s %4s %5s' % (
        '章节', '行数', 'H1', '小节', '前段', '编号连续', '围栏', '小算题',
        '页脚', '坏链', '占位', '$', 'PASS'))
    print('-' * 108)
    bad = []
    for idx, f in enumerate(files):
        r = check(os.path.join(BOOK, f), is_first=(idx == 0),
                  is_last=(idx == len(files) - 1))
        print('%-30s %5d %3d %4d %5s %6s %5s %5d %5s %6s %4d %4d %5s' % (
            r['file'][:30], r['lines'], r['h1'], r['secs'],
            r['sec_prefix'],
            'OK' if r['sec_cont'] else '**NO**',
            'Y' if r['fence_even'] else 'N', r['xiaosuan'],
            ('上' if r['has_prev'] else '-') + ('下' if r['has_next'] else '-'),
            r['bad_link'] or '-',
            r['placeholder'], r['dollar'], 'Y' if r['pass_mark'] else '-'))
        why = []
        if r['h1'] != 1:
            why.append('H1=%d' % r['h1'])
        if not r['sec_cont']:
            why.append('小节编号')
        if not r['fence_even']:
            why.append('围栏')
        if r['placeholder']:
            why.append('占位符')
        if r['dollar']:
            why.append('$')
        if r['bad_link']:
            why.append('坏链:' + r['bad_link'])
        if not r['footer_ok']:
            why.append('缺页脚')
        if why:
            bad.append(r['file'] + ' -> ' + ' '.join(why))
    print('')
    print('有问题：')
    for x in bad:
        print('  -', x)
    if not bad:
        print('  无')


if __name__ == '__main__':
    sys.exit(main())
