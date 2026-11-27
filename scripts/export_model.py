"""
One-time export of isolation_forest_bundle.pkl -> model/isolation_forest.json

The Next.js app re-implements the sklearn preprocessing + Isolation Forest
scoring in TypeScript (lib/model.ts), so it needs the fitted parameters in a
portable format. Re-run this only if the model is retrained:

    python scripts/export_model.py
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble._iforest import _average_path_length

ROOT = Path(__file__).resolve().parent.parent
bundle = joblib.load(ROOT / "isolation_forest_bundle.pkl")
model, pre = bundle["model"], bundle["preprocessor"]

num_name, num_pipe, num_cols = pre.transformers_[0]
cat_name, cat_pipe, cat_cols = pre.transformers_[1]
assert num_name == "num" and cat_name == "cat"

imputer, scaler = num_pipe.named_steps["imputer"], num_pipe.named_steps["scaler"]
cat_imputer, onehot = cat_pipe.named_steps["imputer"], cat_pipe.named_steps["onehot"]

n_features = model.n_features_in_
assert model._max_features == n_features, "feature subsampling not supported"

trees = []
for est in model.estimators_:
    t = est.tree_
    is_leaf = t.children_left == -1
    # depth of every node
    depth = np.zeros(t.node_count, dtype=np.int64)
    for node in range(t.node_count):
        if not is_leaf[node]:
            depth[t.children_left[node]] = depth[node] + 1
            depth[t.children_right[node]] = depth[node] + 1
    # sklearn: path length = depth + c(n_samples_in_leaf) - 1 (decision path counts the root)
    leaf_value = (depth + 1) + _average_path_length(t.n_node_samples) - 1.0
    trees.append({
        "f": [int(x) if not l else -1 for x, l in zip(t.feature, is_leaf)],
        "t": [float(x) if not l else 0.0 for x, l in zip(t.threshold, is_leaf)],
        "l": t.children_left.tolist(),
        "r": t.children_right.tolist(),
        "v": [round(float(v), 6) if l else 0.0 for v, l in zip(leaf_value, is_leaf)],
    })

out = {
    "numeric": {
        "columns": list(num_cols),
        "median": imputer.statistics_.tolist(),
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
    },
    "categorical": {
        "columns": list(cat_cols),
        "mostFrequent": [str(x) for x in cat_imputer.statistics_],
        "categories": [[str(c) for c in cats] for cats in onehot.categories_],
    },
    "nFeatures": int(n_features),
    "offset": float(model.offset_),
    "denominator": float(len(model.estimators_) * _average_path_length([model.max_samples_])[0]),
    "trees": trees,
}

dest = ROOT / "model" / "isolation_forest.json"
dest.parent.mkdir(exist_ok=True)
dest.write_text(json.dumps(out, separators=(",", ":")))
print(f"wrote {dest} ({dest.stat().st_size/1e6:.1f} MB)")

# ---- Self-check: write fixtures so the TS port can be verified against sklearn
csv = ROOT / "dataset" / "final_results.csv"
if csv.exists() and "--fixtures" in sys.argv:
    df = pd.read_csv(csv, low_memory=False).sample(500, random_state=0)
    X = df[list(num_cols) + list(cat_cols)].copy()
    for c in ["isLive", "hasSatelliteImage", "is_completed"]:
        X[c] = X[c].astype(float)
    Xp = pre.transform(X)
    dec = model.decision_function(Xp)
    pred = model.predict(Xp)
    fx = [
        {"input": {k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()},
         "decision": float(d), "label": int(p)}
        for row, d, p in zip(X.to_dict("records"), dec, pred)
    ]
    fdest = ROOT / "scripts" / "model_fixtures.json"
    fdest.write_text(json.dumps(fx))
    print(f"wrote {len(fx)} fixtures to {fdest}")
