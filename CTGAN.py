# run_all.py  — end-to-end CTGAN credit-risk pipeline
import os, argparse, math, json
import numpy as np
import pandas as pd

from typing import Dict
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from sklearn.neighbors import NearestNeighbors
from scipy.stats import ks_2samp
import torch
print("CUDA available:", torch.cuda.is_available())
if hasattr(torch.backends, "mps"):
    print("MPS (Apple Silicon) available:", torch.backends.mps.is_available())
try:
    import xgboost as xgb
    HAS_XGB = True
except Exception as e:
    xgb = None
    HAS_XGB = False
    _XGB_IMPORT_ERR = e

def _xgb_params_for(y):
    # Base params
    params = dict(
        n_estimators=400,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.9,
        colsample_bytree=0.9,
        eval_metric="auc",
        n_jobs=-1,
        tree_method="hist",
    )
    # Use GPU if available (NVIDIA CUDA). MPS on Apple is not supported by XGBoost.
    if torch.cuda.is_available():
        params["tree_method"] = "gpu_hist"
    # Class imbalance handling
    try:
        pos = int((y == 1).sum())
        neg = int((y == 0).sum())
        if pos > 0 and neg > 0:
            params["scale_pos_weight"] = neg / max(1, pos)
    except Exception:
        pass
    return params

from sdv.single_table import CTGANSynthesizer
from sdv.metadata import SingleTableMetadata

def load_dataframe(csv_path: str, target: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    # map common aliases to target
    if target not in df.columns:
        if "SeriousDlqin2yrs" in df.columns:
            df = df.rename(columns={"SeriousDlqin2yrs": target})
        elif "class" in df.columns:
            if df["class"].dtype == object:
                df[target] = df["class"].map({"good":0,"bad":1,"Good":0,"Bad":1}).astype(int)
            else:
                df[target] = (df["class"] == 2).astype(int)
        elif "label" in df.columns:
            df = df.rename(columns={"label": target})
        else:
            raise KeyError(f"Target '{target}' not found in {csv_path}")
    # ensure binary int, drop ids, fill NA
    if df[target].dtype == object:
        mapping = {"good":0,"bad":1,"Good":0,"Bad":1}
        df[target] = df[target].map(mapping).fillna(df[target]).astype(int)
    else:
        df[target] = df[target].astype(int)
    for c in ["Unnamed: 0","ID","Id","id"]:
        if c in df.columns and c != target:
            df = df.drop(columns=[c])
    num_cols = [c for c in df.columns if c != target and pd.api.types.is_numeric_dtype(df[c])]
    if num_cols:
        df[num_cols] = df[num_cols].fillna(df[num_cols].median())
    return df

def get_splits(df, target, test_size, valid_size, seed):
    X = df.drop(columns=[target]); y = df[target].astype(int)
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)
    valid_ratio = valid_size / (1 - test_size)
    X_va, X_te, y_va, y_te = train_test_split(X_tmp, y_tmp, test_size=1-valid_ratio, random_state=seed, stratify=y_tmp)
    tr = pd.concat([X_tr, y_tr], axis=1)
    va = pd.concat([X_va, y_va], axis=1)
    te = pd.concat([X_te, y_te], axis=1)
    return tr, va, te

def build_preprocessor(df, target):
    num_cols = [c for c in df.columns if c != target and pd.api.types.is_numeric_dtype(df[c])]
    cat_cols = [c for c in df.columns if c != target and not pd.api.types.is_numeric_dtype(df[c])]
    transformers = []
    if num_cols: transformers.append(("num", StandardScaler(), num_cols))
    if cat_cols: transformers.append(("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols))
    if transformers:
        return ColumnTransformer(transformers=transformers, remainder="drop")
    else:
        from sklearn.preprocessing import FunctionTransformer
        return FunctionTransformer(lambda X: X)

def build_classifier(y_train=None, require_xgb: bool = False):
    """Return an XGBClassifier if available (GPU if CUDA), otherwise LogisticRegression.
    If require_xgb=True and xgboost is missing, raise an informative ImportError.
    """
    if not HAS_XGB:
        if require_xgb:
            raise ImportError(
                f"XGBoost is not available in this environment. Original import error: {_XGB_IMPORT_ERR}\n"
                "On macOS, install libomp and xgboost inside your venv, e.g.:\n"
                "  brew install libomp\n"
                "  pip install --upgrade pip setuptools wheel\n"
                "  pip install xgboost\n"
                "On NVIDIA/CUDA, you can optionally build with GPU support and the code will use 'gpu_hist'."
            )
        # Fallback: LogisticRegression (balanced) so the pipeline still runs on macOS without xgboost
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(max_iter=1000, class_weight="balanced")
    # XGBoost path
    params = _xgb_params_for(y_train)
    return xgb.XGBClassifier(**params)

def eval_metrics(pipe: Pipeline, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
    proba = pipe.predict_proba(X)[:,1]
    pred = (proba >= 0.5).astype(int)
    return {
        "auc": float(roc_auc_score(y, proba)),
        "pr_auc": float(average_precision_score(y, proba)),
        "f1": float(f1_score(y, pred)),
        "recall_default": float(((pred==1) & (y==1)).sum() / max(1,(y==1).sum()))
    }

def train_ctgan(train_df, target, epochs, batch_size):
    meta = SingleTableMetadata(); meta.detect_from_dataframe(train_df)
    meta.update_column(target, sdtype="categorical")

    # Prefer NVIDIA CUDA if available; SDV/CTGAN supports CUDA, not Apple MPS.
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        print("[CTGAN] Using CUDA GPU")
    else:
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            print("[CTGAN] Apple MPS detected, but CTGAN/SDV does not officially support MPS; falling back to CPU.")
        else:
            print("[CTGAN] No GPU detected; running on CPU.")

    # Construct synthesizer; prefer CUDA when available. Keep pac=1 to avoid divisibility asserts.
    try:
        synth = CTGANSynthesizer(
            meta,
            epochs=epochs,
            batch_size=batch_size,
            pac=1,
            cuda=use_cuda,
            verbose=True,
        )
    except TypeError:
        # Older SDV versions may not accept `cuda`; proceed without it (auto-detects CUDA if supported)
        synth = CTGANSynthesizer(
            meta,
            epochs=epochs,
            batch_size=batch_size,
            pac=1,
            verbose=True,
        )

    synth.fit(train_df)
    return synth

def sample_conditional(synth, target, n_rows, ratio):
    """Sample conditionally using SDV>=1.24 API (CTGANSynthesizer.sample_from_conditions)."""
    n1 = int(n_rows * ratio)
    n0 = n_rows - n1
    cond1 = pd.DataFrame({target: [1] * n1})
    cond0 = pd.DataFrame({target: [0] * n0})
    s1 = synth.sample_from_conditions(conditions=cond1)
    s0 = synth.sample_from_conditions(conditions=cond0)
    return pd.concat([s1, s0], ignore_index=True)

def privacy_checks(real, synth):
    num_cols = real.select_dtypes(include=[np.number]).columns
    R = real[num_cols].copy(); S = synth[num_cols].copy()
    scaler = StandardScaler().fit(R)
    R_ = scaler.transform(R); S_ = scaler.transform(S)
    nn = NearestNeighbors(n_neighbors=1).fit(R_)
    dists, _ = nn.kneighbors(S_, n_neighbors=1)
    d = dists.ravel()
    # membership proxy
    real_ = R.copy(); real_["__label"] = 1
    synth_ = S.copy(); synth_["__label"] = 0
    df_ = pd.concat([real_, synth_], ignore_index=True)
    y = df_["__label"].values
    X = df_.drop(columns=["__label"]).fillna(0)
    idx = np.random.permutation(len(X)); split = int(0.7*len(X))
    tr, te = idx[:split], idx[split:]
    clf = LogisticRegression(max_iter=1000).fit(X.iloc[tr], y[tr])
    proba = clf.predict_proba(X.iloc[te])[:,1]
    auc = float(roc_auc_score(y[te], proba))
    return {
        "nn_mean": float(np.mean(d)),
        "nn_min": float(np.min(d)),
        "nn_p05": float(np.percentile(d, 5)),
        "nn_p50": float(np.percentile(d, 50)),
        "membership_proxy_auc": auc
    }

def main(args):
    np.random.seed(args.seed)
    if not os.path.exists(args.csv):
        # create small toy dataset so pipeline runs
        os.makedirs(os.path.dirname(args.csv), exist_ok=True)
        n = 1000; rng = np.random.default_rng(args.seed)
        income = rng.normal(50000, 15000, n).clip(5000, None)
        age = rng.integers(21, 75, n); debts = rng.gamma(2.0, 2000, n)
        late = rng.binomial(1, 0.1, n)
        logit = -3.0 + 0.00003*debts + 0.8*late - 0.000015*income + 0.01*(35-age)
        p = 1/(1+np.exp(-logit)); y = rng.binomial(1, p)
        toy = pd.DataFrame({"income":income,"age":age,"debts":debts,"late_flag":late, args.target:y})
        toy.to_csv(args.csv, index=False)
        print(f"[info] Created toy dataset at {args.csv}. Replace with real CSV when ready.")

    df = load_dataframe(args.csv, args.target)
    train_df, valid_df, test_df = get_splits(df, args.target, args.test_size, args.valid_size, args.seed)
    print("Shapes:", train_df.shape, valid_df.shape, test_df.shape)
    print("Default rates:", train_df[args.target].mean(), valid_df[args.target].mean(), test_df[args.target].mean())
    # Baseline
    pre = build_preprocessor(train_df, args.target)
    Xtr, ytr = train_df.drop(columns=[args.target]), train_df[args.target]
    clf = build_classifier(ytr, require_xgb=args.require_xgb)
    pipe = Pipeline([("pre", pre), ("model", clf)])
    Xte, yte = test_df.drop(columns=[args.target]), test_df[args.target]
    pipe.fit(Xtr, ytr)
    baseline = eval_metrics(pipe, Xte, yte)
    print("[baseline]", baseline, "| model:", type(clf).__name__)

    # CTGAN & samples
    synth = train_ctgan(train_df, args.target, args.epochs, args.batch)
    synth_stress = sample_conditional(synth, args.target, args.sample, args.stress_ratio)
    synth_aug = sample_conditional(synth, args.target, args.sample, args.aug_ratio)

    # Fidelity
    ks = {}
    numeric_cols = [c for c in train_df.columns if c != args.target and pd.api.types.is_numeric_dtype(train_df[c])]
    for col in numeric_cols[:10]:
        r = pd.to_numeric(train_df[col], errors="coerce").dropna()
        s = pd.to_numeric(synth_stress[col], errors="coerce").dropna()
        if len(r)>1 and len(s)>1:
            stat, p = ks_2samp(r, s)
            ks[col] = {"stat": float(stat), "pvalue": float(p)}
    rc = train_df.drop(columns=[args.target]).corr(numeric_only=True)
    sc = synth_stress.drop(columns=[args.target]).corr(numeric_only=True)
    corr_diff = float((rc - sc).abs().stack().mean())

    # TSTR
    pre_t = build_preprocessor(pd.concat([synth_stress, test_df], axis=0), args.target)
    Xs, ys = synth_stress.drop(columns=[args.target]), synth_stress[args.target]
    clf_t = build_classifier(ys, require_xgb=args.require_xgb)
    pipe_t = Pipeline([("pre", pre_t), ("model", clf_t)])
    pipe_t.fit(Xs, ys)
    tstr = eval_metrics(pipe_t, Xte, yte)

    # Augment
    aug_df = pd.concat([train_df, synth_aug], axis=0).sample(frac=1.0, random_state=args.seed)
    Xa, ya = aug_df.drop(columns=[args.target]), aug_df[args.target]
    clf_a = build_classifier(ya, require_xgb=args.require_xgb)
    pre_a = build_preprocessor(aug_df, args.target)
    pipe_a = Pipeline([("pre", pre_a), ("model", clf_a)])
    pipe_a.fit(Xa, ya)
    augment = eval_metrics(pipe_a, Xte, yte)

    # Privacy
    privacy = privacy_checks(train_df.drop(columns=[args.target]), synth_stress.drop(columns=[args.target]))

    summary = {
        "baseline": baseline,
        "tstr": tstr,
        "augment": augment,
        "fidelity": {"ks": ks, "corr_diff_mean_abs": corr_diff},
        "privacy": privacy
    }
    os.makedirs("artifacts", exist_ok=True)
    with open("artifacts/metrics.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved artifacts/metrics.json")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="data/GiveMeSomeCredit.csv")
    p.add_argument("--target", default="default")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--sample", type=int, default=5000)
    p.add_argument("--stress_ratio", type=float, default=0.5)
    p.add_argument("--aug_ratio", type=float, default=0.2)
    p.add_argument("--test_size", type=float, default=0.2)
    p.add_argument("--valid_size", type=float, default=0.2)
    p.add_argument("--require_xgb", action="store_true", help="If set, raise an error when xgboost is unavailable instead of falling back to LogisticRegression.")
    args = p.parse_args()
    main(args)