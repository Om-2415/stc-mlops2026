"""Edge model: a small MLP on the same features, exported to ONNX and quantised to INT8.

usage: python src/edge.py
writes models/edge/mlp_sklearn.joblib   original scikit-learn pipeline (StandardScaler + MLPClassifier)
       models/edge/mlp_fp32.onnx        the same pipeline in ONNX (skl2onnx), float32
       models/edge/mlp_int8.onnx        dynamic INT8 quantisation of the FP32 model (ONNX Runtime)
       models/edge/edge_meta.json       feature order, decision threshold, parity check

The ONNX graph takes a float32 matrix of the 9 numeric features below; the (cheap) feature
engineering stays in Python (to_matrix), exactly as it would on the edge device.
"""
import json
import pathlib
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import f1_score, precision_recall_curve, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features import ENGINEERED, SENSORS, TARGET, TYPE_ORDER, add_engineered  # noqa: E402

OUT = ROOT / "models" / "edge"
DATA = ROOT / "data" / "processed"
FEATURES = ["Type code"] + SENSORS + ENGINEERED
PATHS = {"sklearn": OUT / "mlp_sklearn.joblib", "fp32": OUT / "mlp_fp32.onnx", "int8": OUT / "mlp_int8.onnx"}
warnings.filterwarnings("ignore", category=UserWarning)


def to_matrix(df: pd.DataFrame) -> np.ndarray:
    """Raw AI4I rows -> float32 matrix [Type code, 5 sensors, 3 engineered features]."""
    eng = add_engineered(df)
    code = df["Type"].map({t: i for i, t in enumerate(TYPE_ORDER)})
    return np.column_stack([code, eng[SENSORS + ENGINEERED]]).astype(np.float32)


def load(split: str):
    df = pd.read_csv(DATA / f"{split}.csv")
    return to_matrix(df), df[TARGET].to_numpy()


def build(p: dict) -> Pipeline:
    return Pipeline([
        ("scale", StandardScaler()),
        ("mlp", MLPClassifier(hidden_layer_sizes=tuple(p["hidden_layers"]), alpha=p["alpha"],
                              max_iter=p["max_iter"], random_state=p["seed"])),
    ])


def choose_threshold(p: dict, X, y) -> float:
    """Best out-of-fold F1 among thresholds whose out-of-fold recall is >= min_recall."""
    oof = cross_val_predict(build(p), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=p["seed"]),
                            method="predict_proba")[:, 1]
    prec, rec, thr = precision_recall_curve(y, oof)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    ok = rec[:-1] >= p["min_recall"]
    return float(thr[int(np.argmax(np.where(ok, f1[:-1], -1)))])


def export_onnx(model: Pipeline, path: pathlib.Path) -> None:
    from skl2onnx import to_onnx

    onx = to_onnx(model, X=np.zeros((1, len(FEATURES)), np.float32),
                  options={id(model[-1]): {"zipmap": False}},     # plain probability tensor
                  target_opset={"": 17, "ai.onnx.ml": 3})
    path.write_bytes(onx.SerializeToString())


def quantise(src: pathlib.Path, dst: pathlib.Path) -> None:
    import logging

    from onnxruntime.quantization import QuantType, quantize_dynamic

    logging.getLogger().setLevel(logging.ERROR)  # hides ORT's generic "consider pre-processing" hint
    # Weights stored as INT8; activations are quantised on the fly at run time (no calibration data needed).
    quantize_dynamic(str(src), str(dst), weight_type=QuantType.QInt8)


def session(path: pathlib.Path):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def onnx_proba(sess, X: np.ndarray) -> np.ndarray:
    out = sess.run(None, {sess.get_inputs()[0].name: X})
    return out[1][:, 1]                      # outputs: [label, probabilities]


def main() -> dict:
    p = yaml.safe_load((ROOT / "params.yaml").read_text())["edge"]
    X, y = load("train")
    Xt, yt = load("test")
    threshold = choose_threshold(p, X, y)
    model = build(p).fit(X, y)

    OUT.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, PATHS["sklearn"])
    export_onnx(model, PATHS["fp32"])
    quantise(PATHS["fp32"], PATHS["int8"])

    p_sk = model.predict_proba(Xt)[:, 1]
    report = {"features": FEATURES, "threshold": round(threshold, 6), "hidden_layers": p["hidden_layers"],
              "test_rows": len(yt), "models": {}}
    print(f"MLP {p['hidden_layers']} trained on {len(y)} rows; threshold {threshold:.3f} "
          f"(best out-of-fold F1 with recall >= {p['min_recall']})")
    print(f"{'model':<10}{'size KB':>9}{'max |dp| vs sklearn':>21}{'same label':>12}{'F1':>7}{'recall':>8}")
    for name, path in PATHS.items():
        proba = p_sk if name == "sklearn" else onnx_proba(session(path), Xt)
        pred = (proba >= threshold).astype(int)
        diff = float(np.max(np.abs(proba - p_sk)))
        same = float(np.mean(pred == (p_sk >= threshold)))
        m = {"size_kb": round(path.stat().st_size / 1024, 1), "max_abs_diff": diff, "label_agreement": same,
             "f1": round(f1_score(yt, pred), 4), "recall": round(recall_score(yt, pred), 4)}
        report["models"][name] = m
        print(f"{name:<10}{m['size_kb']:>9.1f}{diff:>21.2e}{same:>12.2%}{m['f1']:>7.3f}{m['recall']:>8.3f}")
    fp32 = report["models"]["fp32"]
    report["parity_ok"] = fp32["max_abs_diff"] < 1e-4 and fp32["label_agreement"] == 1.0
    print(f"ONNX FP32 parity on {len(yt)} test rows: "
          f"{'PASS' if report['parity_ok'] else 'FAIL'} (max |dp| {fp32['max_abs_diff']:.2e}, "
          f"labels identical {fp32['label_agreement']:.2%})")
    (OUT / "edge_meta.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
