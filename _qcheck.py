import io, sys, re
for fn in sys.argv[1:]:
    t = io.open(fn, encoding='utf-8').read().split('\n')
    infence = False
    hits = []
    for i, ln in enumerate(t, 1):
        s = ln.strip()
        if s.startswith('```'):
            infence = not infence
            continue
        if infence:
            continue
        if '"' in ln:
            hits.append((i, ln))
    print('==== %s : %d hits' % (fn, len(hits)))
    for i, ln in hits:
        print('%5d | %s' % (i, ln))
