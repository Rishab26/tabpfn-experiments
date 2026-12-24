"""Joint score for each pair of folds left out: init_{a}_{b} = score of fold b from a fit without folds a and b.
a == b is the held-out score. Usage: make_joint.py part nparts"""
import sys, itertools
from common import *

part, n = int(sys.argv[1]), int(sys.argv[2])
for i, (a, b) in enumerate(itertools.combinations_with_replacement(range(5), 2)):
    if i % n != part: continue
    tr = (F != a) & (F != b); G = design(df, tr); ev = ~tr; s = joint(G, Y, tr, ev); f = F[ev]
    np.save(f"{OUT}init_{a}_{b}.npy", s[f == b]); np.save(f"{OUT}init_{b}_{a}.npy", s[f == a])
    print(a, b, round(auc(Y[F == b], s[f == b]), 5), flush=True)
