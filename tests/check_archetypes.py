"""Checks a --feat_archetype_similarity table against its inputs (MySQL, via ~/.my.cnf).

Recomputes every group's cosine similarity to every archetype from the -f embedding table and the archetype table
(the statement-level archetype table with --pooling max; the -f mean subtracted with --centering) and checks that
the output table has one row per group and archetype, similarities (group_norm) within 1e-6 of the recomputed ones,
and each group's number of non-NULL messages in value. --self_match is for -f being the archetype statements
themselves (-c message_id): each statement must be most similar to its own construct, and with max pooling have
similarity 1 to it. Prints PASS/FAIL lines and 'archetype similarities ok' when every check passes.

Usage: python3 check_archetypes.py DB MSG_TABLE GROUP_FIELD TARGET_EMB_TABLE ARCHETYPE_EMB_TABLE OUTPUT_TABLE
           [--pooling mean|max] [--centering] [--self_match] [--message_field message] [--messageid_field message_id]
"""
import argparse, os
from collections import defaultdict
import numpy as np
import MySQLdb

ap = argparse.ArgumentParser()
for a in ('db', 'msg_table', 'group_field', 'target', 'archetypes', 'output'):
    ap.add_argument(a)
ap.add_argument('--pooling', default='mean', choices=['mean', 'max'])
ap.add_argument('--centering', action='store_true')
ap.add_argument('--self_match', action='store_true')
ap.add_argument('--message_field', default='message')
ap.add_argument('--messageid_field', default='message_id')
args = ap.parse_args()

cur = MySQLdb.connect(db=args.db, read_default_file=os.path.expanduser('~/.my.cnf'), charset='utf8mb4').cursor()

def vectors(table):
    """group_id (str) => {feat: group_norm}"""
    cur.execute('SELECT group_id, feat, group_norm FROM `%s`' % table)
    d = defaultdict(dict)
    for g, f, v in cur.fetchall():
        d[str(g)][f] = float(v)
    return d

ok = True
def report(good, msg):
    global ok
    print('%s %s' % ('PASS' if good else 'FAIL', msg))
    ok = ok and good

target = vectors(args.target)
_, archName, archCorpus, archCategory = args.archetypes.split('$')[:4]
if args.pooling == 'mean': #one vector per construct
    arch = vectors(args.archetypes)
    feats = sorted(next(iter(arch.values())))
    archVecs = {c: [np.array([v.get(f, 0.0) for f in feats])] for c, v in arch.items()}
else: #one vector per statement, grouped by construct through the archetype message table
    stmts = vectors('feat$%s$%s$%s' % (archName, archCorpus, args.messageid_field))
    feats = sorted(next(iter(stmts.values())))
    cur.execute('SELECT %s, %s FROM `%s`' % (args.messageid_field, archCategory, archCorpus))
    archVecs = defaultdict(list)
    for mid, c in cur.fetchall():
        if str(mid) in stmts:
            archVecs[c].append(np.array([stmts[str(mid)].get(f, 0.0) for f in feats]))
report(set(feats) == set(next(iter(target.values()))), 'archetype and -f tables have the same %d features' % len(feats))

groups = sorted(target)
X = np.array([[target[g].get(f, 0.0) for f in feats] for g in groups])
mu = X.mean(axis=0) if args.centering else np.zeros(len(feats))
Xc = X - mu
expected = {}
for c, vecs in archVecs.items():
    sims = [Xc @ (v - mu) / (np.linalg.norm(Xc, axis=1) * np.linalg.norm(v - mu)) for v in vecs]
    expected[c] = np.max(sims, axis=0)

cur.execute('SELECT group_id, feat, value, group_norm FROM `%s`' % args.output)
rows = cur.fetchall()
out = {(str(g), c): (int(n), float(s)) for g, c, n, s in rows}
report(len(rows) == len(groups) * len(archVecs) == len(out),
       '%s has %d rows for %d groups x %d archetypes' % (args.output, len(rows), len(groups), len(archVecs)))
err = max(abs(out[(g, c)][1] - expected[c][i]) if (g, c) in out else np.inf
          for c in expected for i, g in enumerate(groups))
report(err < 1e-6, 'similarities match cosine recomputed from the embeddings (%s pooling%s; max difference %.2g)'
       % (args.pooling, ', centered' if args.centering else '', err))
report(all(-1 - 1e-9 <= s <= 1 + 1e-9 for _, s in out.values()), 'similarities are within [-1, 1]')

cur.execute('SELECT %s, COUNT(%s) FROM `%s` GROUP BY %s' % (args.group_field, args.message_field, args.msg_table, args.group_field))
counts = {str(g): int(n) for g, n in cur.fetchall()}
wrong = [(g, c, n) for (g, c), (n, _) in out.items() if n != counts.get(g)]
report(not wrong, 'value is each group\'s message count%s' % ('' if not wrong else ' (e.g. group %s %s: %d)' % wrong[0]))

if args.self_match: #-f is the archetype statements themselves, grouped by message id
    cur.execute('SELECT %s, %s FROM `%s`' % (args.messageid_field, archCategory, archCorpus))
    own = {str(mid): c for mid, c in cur.fetchall()}
    cs = sorted(archVecs)
    best = {g: cs[int(np.argmax([out[(g, c)][1] for c in cs]))] for g in groups}
    misses = [g for g in groups if best[g] != own[g]]
    report(not misses, 'each archetype statement is most similar to its own construct (%d of %d)'
           % (len(groups) - len(misses), len(groups)))
    if args.pooling == 'max':
        low = min(out[(g, own[g])][1] for g in groups)
        report(low > 1 - 1e-5, 'with max pooling each statement has similarity 1 to its own construct (min %.6f)' % low)

print('archetype similarities ok' if ok else 'archetype similarity check FAILED')
