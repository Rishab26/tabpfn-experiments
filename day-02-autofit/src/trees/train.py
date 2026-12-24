"""Boosted trees on all five folds. Usage: train.py name lib start(raw|joint) leaves lr rounds folds
Saves the held-out log-odds at every STEP rounds, so the round count can be chosen without fold 0."""
import sys, time
from common import *

name, lib, start, leaves, lr, rounds = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), float(sys.argv[5]), int(sys.argv[6])
folds = [int(x) for x in sys.argv[7]]; STEP = 50; NT = 4
X = df[cols].copy(); cat = [c for c in cols if c not in num]
for c in cat: X[c] = pd.factorize(X[c].astype(str), sort=True)[0]
X = X.astype("float32")
for a in folds:
    t0 = time.time(); tr, va = F != a, F == a; S = np.zeros(len(Y))
    if start == "joint":
        for b in range(5): S[F == b] = np.load(f"{OUT}init_{a}_{b}.npy")
    if lib == "lgb":
        import lightgbm as lgb
        d = lgb.Dataset(X[tr], Y[tr], init_score=S[tr] if start == "joint" else None, categorical_feature=cat, params=dict(max_bin=1023, min_data_in_bin=3))
        m = lgb.train(dict(objective="binary", learning_rate=lr, num_leaves=leaves, min_data_in_leaf=300, feature_fraction=.4, bagging_fraction=.8, bagging_freq=1, lambda_l2=20, max_bin=1023, cat_smooth=50, num_threads=NT, verbosity=-1, seed=a), d, rounds)
        p, out = np.zeros(va.sum()), []
        for i in range(0, rounds, STEP): p = p + m.predict(X[va], start_iteration=i, num_iteration=STEP, raw_score=True, num_threads=NT); out.append(p + S[va])
    else:
        import xgboost as xgb
        prm = dict(objective="binary:logistic", eta=lr, max_depth=leaves, min_child_weight=30, colsample_bytree=.4, subsample=.8, reg_lambda=20, max_bin=1024, tree_method="hist", nthread=NT)
        d = xgb.QuantileDMatrix(X[tr], Y[tr], max_bin=1024, nthread=NT); v = xgb.DMatrix(X[va], nthread=NT)
        if start == "raw":
            m = xgb.train(dict(prm, seed=a), d, rounds)
            out = [m.predict(v, output_margin=True, iteration_range=(0, i + STEP)) for i in range(0, rounds, STEP)]
        else:  # with a base margin XGBoost slows down every round, so train in short blocks and carry the margin forward
            mt, mv, out, B = S[tr].astype("float32"), S[va].astype("float32"), [], 25
            for i in range(0, rounds, B):
                d.set_base_margin(mt); v.set_base_margin(mv); m = xgb.train(dict(prm, seed=a * 10000 + i), d, B)
                mt, mv = m.predict(d, output_margin=True), m.predict(v, output_margin=True)
                if (i + B) % STEP == 0: out.append(mv)
    P = np.array(out, "float32"); np.save(f"{OUT}curve_{name}_{a}.npy", P); c = [auc(Y[va], q) for q in P]
    print(name, a, "best round", (int(np.argmax(c)) + 1) * STEP, "%.5f" % max(c), "last %.5f" % c[-1], round(time.time() - t0), "s", flush=True)
