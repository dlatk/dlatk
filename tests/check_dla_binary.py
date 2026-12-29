"""Checks DLA of a binary outcome with --logistic_reg and with --IDP (both run with --no_correction --csv) against
their inputs (MySQL, via ~/.my.cnf).

--logistic_reg: for N features, refits a logistic regression of the outcome on an intercept and the z-scored
group_norm (0 for groups without the feature) over groups with at least GFT words in WORD_TABLE and a non-NULL
outcome, and checks the coefficient and p-value in the csv (an intercept matters for an unbalanced outcome).
--IDP: recomputes every feature's informative Dirichlet prior z-score (Monroe et al., 2008) from summed counts
(value): the prior is the feature's count in the whole table scaled to each class's size. Checks z and the
two-sided p-value of N features in the csv, and that the p-values are not all the same.
Prints PASS/FAIL lines and 'dla binary ok' when every check passes.

Usage: python3 check_dla_binary.py DB FEAT_TABLE WORD_TABLE GFT OUTCOME_TABLE GROUP_FIELD OUTCOME LOGISTIC_CSV IDP_CSV [--n 25]
"""
import argparse, csv, os
from collections import defaultdict
import numpy as np
import MySQLdb
import statsmodels.api as sm
from scipy.stats import zscore, norm

ap = argparse.ArgumentParser()
for a in ('db', 'feat', 'word_table', 'gft', 'outcome_table', 'group_field', 'outcome', 'logistic_csv', 'idp_csv'):
    ap.add_argument(a)
ap.add_argument('--n', type=int, default=25)
args = ap.parse_args()
TOL = 1e-4 #relative tolerance (the csv rounds nothing, but fits converge to ~1e-8)

cur = MySQLdb.connect(db=args.db, read_default_file=os.path.expanduser('~/.my.cnf'), charset='utf8mb4').cursor()

ok = True
def report(good, msg):
    global ok
    ok = ok and good
    print(('PASS: ' if good else 'FAIL: ') + msg)

def readDLA(path, outcome):
    """feature -> (statistic, p) for outcome, from a dlatk --csv correlation file (settings, blank line, then the table)"""
    with open(path, newline='') as f:
        lines = f.read().splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith('feature,'))
    rows = csv.reader(lines[start:])
    col = next(rows).index(outcome)
    out = dict()
    for row in rows:
        if not row: #end of the table (a sorted copy follows)
            break
        if len(row) > col + 1 and row[col] not in ('', 'nan'):
            out[row[0]] = (float(row[col]), float(row[col + 1]))
    return out

def close(a, b):
    return abs(a - b) <= TOL * max(1.0, abs(a), abs(b))

cur.execute('SELECT group_id FROM `%s` GROUP BY group_id HAVING SUM(value) >= %s' % (args.word_table, args.gft))
kept = set(str(g) for (g,) in cur.fetchall())
cur.execute('SELECT `%s`, `%s` FROM `%s` WHERE `%s` IS NOT NULL' % (args.group_field, args.outcome, args.outcome_table, args.outcome))
y = {str(g): float(v) for g, v in cur.fetchall() if str(g) in kept}
groups = sorted(y)
labels = sorted(set(y.values()))
assert len(labels) == 2, 'outcome must be binary'
cur.execute('SELECT group_id, feat, group_norm, value FROM `%s`' % args.feat)
gn, counts, allCounts = defaultdict(dict), defaultdict(lambda: [0.0, 0.0]), defaultdict(float)
for g, f, v, c in cur.fetchall():
    g = str(g)
    allCounts[f] += int(c)
    if g in y:
        gn[f][g] = float(v)
        counts[f][labels.index(y[g])] += int(c)
print('%d groups (%d with outcome %s = %g), %d features' % (len(groups), sum(1 for g in groups if y[g] == labels[1]), args.outcome, labels[1], len(allCounts)))

# --logistic_reg: logistic regression with an intercept on the z-scored feature
lr = readDLA(args.logistic_csv, args.outcome)
yv = np.array([y[g] for g in groups])
feats = [f for f in sorted(lr) if f in gn][:args.n]
bad = []
for f in feats:
    x = zscore(np.array([gn[f].get(g, 0.0) for g in groups]))
    res = sm.Logit(yv, sm.add_constant(x)).fit(disp=False)
    if not (close(res.params[-1], lr[f][0]) and close(res.pvalues[-1], lr[f][1])):
        bad.append('%s: csv %.6g p %.6g, refit %.6g p %.6g' % (f, lr[f][0], lr[f][1], res.params[-1], res.pvalues[-1]))
report(len(feats) > 0 and not bad, '--logistic_reg coefficients and p-values of %d features match a logistic regression with an intercept%s'
       % (len(feats), ('; ' + '; '.join(bad[:3])) if bad else ''))

# --IDP: informative Dirichlet prior z-scores from summed counts, two-sided p
idp = readDLA(args.idp_csv, args.outcome)
tot = sum(allCounts.values())
s1, s2 = sum(c[0] for c in counts.values()), sum(c[1] for c in counts.values())
f1, f2 = s1 / tot, s2 / tot
def idpZ(f):
    a1, a2 = counts[f][0] + f1 * allCounts[f], counts[f][1] + f2 * allCounts[f]
    l1, l2 = a1 / ((s1 + f1 * tot) - a1), a2 / ((s2 + f2 * tot) - a2)
    return (np.log(l2) - np.log(l1)) / np.sqrt(1.0 / a1 + 1.0 / a2)
feats = sorted(idp)[:args.n] + sorted(idp, key=lambda f: -abs(idp[f][0]))[:args.n] #alphabetical and strongest
bad = []
for f in feats:
    z = idpZ(f)
    if not (close(z, idp[f][0]) and close(2 * norm.sf(abs(z)), idp[f][1])):
        bad.append('%s: csv z %.6g p %.6g, recomputed z %.6g p %.6g' % (f, idp[f][0], idp[f][1], z, 2 * norm.sf(abs(z))))
report(len(idp) == len(allCounts) and not bad, '--IDP z-scores and p-values of %d features match the counts (%d of %d features in the csv)%s'
       % (len(feats), len(idp), len(allCounts), ('; ' + '; '.join(bad[:3])) if bad else ''))
ps = [p for z, p in idp.values()]
report(len(set(ps)) > 1 and min(ps) < 0.05, '--IDP p-values vary (%d distinct, smallest %.3g)' % (len(set(ps)), min(ps)))

print('dla binary ok' if ok else 'dla binary FAILED')
