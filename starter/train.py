import argparse
import csv
import os
import pickle
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from features import load_wav, speech_before, frame_energy_db, f0_contour

def get_voicing_duration(f0, hop_ms=10):
    voiced_mask = f0 > 0
    if not np.any(voiced_mask):
        return 0.0
    rev = voiced_mask[::-1]
    idx = np.argmin(rev)
    if rev[idx] == False:
        return float(idx * hop_ms / 1000.0)
    else:
        return float(len(rev) * hop_ms / 1000.0)

def get_slope(y):
    if len(y) < 2:
        return 0.0
    x = np.arange(len(y))
    slope = np.polyfit(x, y, 1)[0]
    return float(slope)

def extract_features(x, sr, pause_start, pause_index):
    # Expanded window to 2.0s
    seg = speech_before(x, sr, pause_start, window_s=2.0)
    
    if len(seg) < sr // 10:
        return np.zeros(12, dtype=np.float32)
    
    e = frame_energy_db(seg, sr)
    f0 = f0_contour(seg, sr)
    voiced = f0[f0 > 0]
    
    e_final = e[-5:].mean() if len(e) >= 5 else 0.0
    e_slope = get_slope(e[-10:]) if len(e) >= 10 else 0.0
    f0_final = voiced[-3:].mean() if len(voiced) >= 3 else 0.0
    f0_slope = get_slope(voiced[-10:]) if len(voiced) >= 10 else 0.0
    v_dur = get_voicing_duration(f0)
    
    e_mean = e.mean() if len(e) > 0 else 0.0
    f0_mean = voiced.mean() if len(voiced) > 0 else 0.0
    e_var = e.var() if len(e) > 0 else 0.0
    f0_var = voiced.var() if len(voiced) > 0 else 0.0
    
    duration_so_far = pause_start
    speaking_rate = len(voiced) / max(1, len(f0))
    
    return np.array([
        e_final, e_slope, 
        f0_final, f0_slope,
        v_dur,
        e_mean, f0_mean,
        e_var, f0_var,
        float(pause_index),
        duration_so_far,
        speaking_rate
    ], dtype=np.float32)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out", default="predictions.csv")
    ap.add_argument("--model_out", default="ckpt.pkl")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(os.path.join(args.data_dir, "labels.csv"))))
    cache = {}
    X, y, groups, keys = [], [], [], []
    for r in rows:
        path = os.path.join(args.data_dir, r["audio_file"])
        if path not in cache:
            cache[path] = load_wav(path)
        x, sr = cache[path]
        pi = float(r["pause_index"])
        X.append(extract_features(x, sr, float(r["pause_start"]), pi))
        y.append(1 if r["label"] == "eot" else 0)
        groups.append(r["turn_id"])
        keys.append((r["turn_id"], r["pause_index"]))
    X, y = np.array(X), np.array(y)
    groups = np.array(groups)

    # 5-fold CV to evaluate generalization securely
    gkf = GroupKFold(n_splits=5)
    aucs = []
    for tr, te in gkf.split(X, y, groups):
        clf = make_pipeline(StandardScaler(), HistGradientBoostingClassifier(
            max_depth=3, l2_regularization=5.0, min_samples_leaf=10, learning_rate=0.05, class_weight="balanced", random_state=42
        ))
        clf.fit(X[tr], y[tr])
        p_te = clf.predict_proba(X[te])[:, 1]
        if len(np.unique(y[te])) > 1:
            aucs.append(roc_auc_score(y[te], p_te))
            
    print(f"5-fold CV Mean AUC: {np.mean(aucs):.3f} (+/- {np.std(aucs):.3f})")

    # Final fit on all data
    clf = make_pipeline(StandardScaler(), HistGradientBoostingClassifier(
        max_depth=3, l2_regularization=5.0, min_samples_leaf=10, learning_rate=0.05, class_weight="balanced", random_state=42
    ))
    clf.fit(X, y)
    with open(args.model_out, "wb") as f:
        pickle.dump(clf, f)
    print(f"Model saved to {args.model_out}")
    
    p = clf.predict_proba(X)[:, 1]
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["turn_id", "pause_index", "p_eot"])
        for (tid, pi), pi_p in zip(keys, p):
            w.writerow([tid, pi, f"{pi_p:.4f}"])
    print(f"wrote {len(keys)} predictions -> {args.out}")

if __name__ == "__main__":
    main()
