"""Retrain Feedback Gate (v2) on Dize's feedback_v2.zip and Jaswanth's gold_dataset_v2.csv.

Outputs:
1. outputs/gate_features_v2.csv
2. outputs/gate_predictions_v2.csv
3. outputs/gate_evaluation_v2.csv
4. outputs/threshold_sweep_results_v2.csv
5. outputs/leave_one_accent_out_v2.csv
6. outputs/gate_shown_map_v2.csv (for Dize: flag_id -> shown)
7. outputs/feedback_v2_gated.zip (for Dize: updated JSONs with shown set by LightGBM gate)
8. models/feedback_gate_lgbm_v2.pkl
"""
from __future__ import annotations

import json
import random
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.gate.baseline import ConfidenceThresholdBaseline
from src.gate.features import NUMERIC_FEATURE_COLS, build_features
from src.gate.train import FeedbackGate

DATA_V2_DIR = Path("data/data")
FEEDBACK_ZIP = DATA_V2_DIR / "feedback_v2.zip"
GOLD_V2_CSV = DATA_V2_DIR / "gold_dataset_v2.csv"
OUTPUTS_DIR = Path("outputs")
MODELS_DIR = Path("models")
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def run_v2_gate(seed: int = 42) -> None:
    print("1. Loading gold_dataset_v2.csv...")
    gold = pd.read_csv(GOLD_V2_CSV)
    print(f"   Loaded {len(gold)} segments across {gold['speaker'].nunique()} speakers.")
    print(f"   Accent clusters: {gold['accent_cluster'].value_counts().to_dict()}")

    # Conversation-disjoint 60/20/20 split
    rng = random.Random(seed)
    convs = sorted(
        gold["speaker"]
        .apply(lambda x: str(x).split("-")[1] if "-" in str(x) else str(x))
        .unique()
    )
    rng.shuffle(convs)
    n_convs = len(convs)
    n_train = int(n_convs * 0.60)
    n_val = int(n_convs * 0.20)
    train_convs = set(convs[:n_train])
    val_convs = set(convs[n_train : n_train + n_val])

    def _get_split(speaker: str) -> str:
        c = str(speaker).split("-")[1] if "-" in str(speaker) else str(speaker)
        if c in train_convs:
            return "train"
        if c in val_convs:
            return "val"
        return "test"

    gold["split"] = gold["speaker"].apply(_get_split)
    print(f"   Split distribution (segments): {gold['split'].value_counts().to_dict()}")

    print("2. Loading JSON records from feedback_v2.zip...")
    records: list[dict] = []
    with zipfile.ZipFile(FEEDBACK_ZIP, "r") as zf:
        json_names = [n for n in zf.namelist() if n.endswith(".json")]
        for n in json_names:
            records.append(json.loads(zf.read(n).decode("utf-8")))
    print(f"   Loaded {len(records)} JSON records.")

    print("3. Extracting gate features from feedback_v2 (new flag_ids)...")
    feat_df = build_features(records)
    print(f"   Extracted features for {len(feat_df)} ASR feedback flags.")

    # Merge speaker, accent_cluster, split from gold_dataset_v2.csv
    seg_meta = gold[["segment_id", "speaker", "accent", "accent_cluster", "l1", "split"]].drop_duplicates("segment_id")
    df = feat_df.merge(seg_meta, on="segment_id", how="left")
    df["accent_cluster"] = df["accent_cluster"].fillna("Other/Unknown")
    df["split"] = df["split"].fillna("train")

    # Filter to labeled ASR flags ('false' or 'genuine')
    labeled_df = df[df["label"].isin(["false", "genuine"])].copy()
    print(f"   Labeled ASR flags: {len(labeled_df)} ({labeled_df['label'].value_counts().to_dict()})")

    # Save gate_features_v2.csv
    feat_out_cols = [
        "segment_id",
        "flag_id",
        "source",
        "speaker",
        "accent_cluster",
        "category",
        "label",
    ] + NUMERIC_FEATURE_COLS + ["split"]
    feat_out_cols = [c for c in feat_out_cols if c in labeled_df.columns]
    labeled_df[feat_out_cols].to_csv(OUTPUTS_DIR / "gate_features_v2.csv", index=False)

    train_df = labeled_df[labeled_df["split"] == "train"].copy()
    val_df = labeled_df[labeled_df["split"] == "val"].copy()
    test_df = labeled_df[labeled_df["split"] == "test"].copy()
    print(f"   Flag splits -> train: {len(train_df)}, val: {len(val_df)}, test: {len(test_df)}")

    # 4. Threshold Sweep on Validation Set
    print("4. Running threshold baseline sweep on validation set...")
    val_confs = val_df["confidence"].fillna(0.0).values
    val_is_gen = (val_df["label"] == "genuine").values
    tot_val_gen = int(np.sum(val_is_gen))
    tot_val_flags = len(val_df)
    sweep_rows = []
    for t in np.linspace(0.05, 0.95, 19):
        t_val = round(float(t), 2)
        shown = val_confs >= t_val
        cov = round(float(np.sum(shown) / tot_val_flags) if tot_val_flags > 0 else 1.0, 4)
        kept_gen = int(np.sum(shown & val_is_gen))
        rec = round(float(kept_gen / tot_val_gen) if tot_val_gen > 0 else 1.0, 4)
        prec = round(float(kept_gen / np.sum(shown)) if np.sum(shown) > 0 else 0.0, 4)
        f1_v = round(float(2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0, 4)
        sweep_rows.append({
            "threshold": t_val,
            "coverage": cov,
            "precision": prec,
            "recall": rec,
            "f1": f1_v,
        })
    pd.DataFrame(sweep_rows).to_csv(OUTPUTS_DIR / "threshold_sweep_results_v2.csv", index=False)

    baseline = ConfidenceThresholdBaseline(target_genuine_recall=0.90).fit(val_df)
    best_thresh = baseline.threshold
    print(f"   Optimal baseline threshold (genuine_recall >= 0.90): {best_thresh:.2f}")

    # 5. Train Logistic Regression and LightGBM gates
    print("5. Training Logistic Regression & LightGBM feedback gates...")
    lr_gate = FeedbackGate(model_type="logistic", target_genuine_recall=0.90, random_state=seed)
    lr_cv = lr_gate.cross_validate(train_df, n_splits=5)
    lr_gate.fit(train_df, val_df)
    print(f"   Logistic Regression CV PR-AUC={lr_cv['pr_auc_mean']:.4f}, ROC-AUC={lr_cv['roc_auc_mean']:.4f}, thresh={lr_gate.threshold:.3f}")

    lgb_gate = FeedbackGate(model_type="lightgbm", target_genuine_recall=0.90, random_state=seed)
    lgb_cv = lgb_gate.cross_validate(train_df, n_splits=5)
    lgb_gate.fit(train_df, val_df)
    print(f"   LightGBM CV PR-AUC={lgb_cv['pr_auc_mean']:.4f}, ROC-AUC={lgb_cv['roc_auc_mean']:.4f}, thresh={lgb_gate.threshold:.3f}")

    # Save trained LightGBM model for demo / future inference
    joblib.dump(lgb_gate, MODELS_DIR / "feedback_gate_lgbm_v2.pkl")

    # 6. Generate predictions across all labeled flags (1 = shown, 0 = suppressed)
    print("6. Generating gate_predictions_v2.csv...")
    thresh_shown = lr_gate.baseline.predict_shown(labeled_df).astype(int)
    lr_shown = lr_gate.predict_shown(labeled_df, use_baseline=False).astype(int)
    lgb_shown = lgb_gate.predict_shown(labeled_df, use_baseline=False).astype(int)

    preds_df = pd.DataFrame({
        "segment_id": labeled_df["segment_id"],
        "flag_id": labeled_df["flag_id"],
        "speaker": labeled_df["speaker"],
        "accent_cluster": labeled_df["accent_cluster"],
        "asr_model": labeled_df["source"],
        "asr_confidence": labeled_df["confidence"].round(4),
        "true_label": labeled_df["label"],
        "threshold_baseline_prediction": thresh_shown,
        "logistic_prediction": lr_shown,
        "lightgbm_prediction": lgb_shown,
        "split": labeled_df["split"],
    })
    preds_df.to_csv(OUTPUTS_DIR / "gate_predictions_v2.csv", index=False)

    # 7. Evaluate on Test Set
    print("7. Evaluating on test set -> gate_evaluation_v2.csv...")
    test_mask = (labeled_df["split"] == "test").values
    test_sub = labeled_df[test_mask].copy()
    y_true_false = (test_sub["label"] == "false").astype(int).values
    is_genuine = (test_sub["label"] == "genuine").values

    scores_base = 1.0 - test_sub["confidence"].fillna(0.5).values
    scores_lr = lr_gate.predict_proba_false(test_sub)
    scores_lgb = lgb_gate.predict_proba_false(test_sub)

    eval_rows = []
    for name, shown_arr, scores in [
        ("Threshold Baseline", thresh_shown[test_mask], scores_base),
        ("Logistic Regression", lr_shown[test_mask], scores_lr),
        ("LightGBM", lgb_shown[test_mask], scores_lgb),
    ]:
        pred_false = (shown_arr == 0).astype(int)
        gen_rec = float(np.sum((shown_arr == 1) & is_genuine) / np.sum(is_genuine)) if np.sum(is_genuine) > 0 else 1.0
        eval_rows.append({
            "model": name,
            "precision": round(float(precision_score(y_true_false, pred_false, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true_false, pred_false, zero_division=0)), 4),
            "f1": round(float(f1_score(y_true_false, pred_false, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_true_false, scores)), 4),
            "pr_auc": round(float(average_precision_score(y_true_false, scores)), 4),
            "genuine_recall": round(gen_rec, 4),
        })

    eval_df = pd.DataFrame(eval_rows)
    eval_df.to_csv(OUTPUTS_DIR / "gate_evaluation_v2.csv", index=False)
    print(eval_df.to_string(index=False))

    # 8. Leave-One-Accent-Out Evaluation
    print("8. Running Leave-One-Accent-Out cross-validation...")
    loao_rows = []
    for held_out in sorted(labeled_df["accent_cluster"].unique()):
        tr_acc = labeled_df[labeled_df["accent_cluster"] != held_out].copy()
        te_acc = labeled_df[labeled_df["accent_cluster"] == held_out].copy()
        if len(te_acc) == 0 or te_acc["label"].nunique() < 2:
            continue
        m = FeedbackGate(model_type="lightgbm", target_genuine_recall=0.90, random_state=seed)
        m.fit(tr_acc)
        scores = m.predict_proba_false(te_acc)
        shown_acc = m.predict_shown(te_acc, use_baseline=False)
        pred_false = (~shown_acc).astype(int)
        y_acc = (te_acc["label"] == "false").astype(int).values
        is_gen_acc = (te_acc["label"] == "genuine").values
        gen_rec_acc = float(np.sum(shown_acc & is_gen_acc) / np.sum(is_gen_acc)) if np.sum(is_gen_acc) > 0 else 1.0
        loao_rows.append({
            "held_out_accent": held_out,
            "precision": round(float(precision_score(y_acc, pred_false, zero_division=0)), 4),
            "recall": round(float(recall_score(y_acc, pred_false, zero_division=0)), 4),
            "f1": round(float(f1_score(y_acc, pred_false, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_acc, scores)), 4),
            "pr_auc": round(float(average_precision_score(y_acc, scores)), 4),
            "genuine_recall": round(gen_rec_acc, 4),
        })
    loao_df = pd.DataFrame(loao_rows)
    loao_df.to_csv(OUTPUTS_DIR / "leave_one_accent_out_v2.csv", index=False)
    print(loao_df.to_string(index=False))

    # 9. Export Dize's flag_id -> shown mapping & gated feedback_v2_gated.zip
    print("9. Exporting Dize's flag_id -> shown mapping and gated feedback_v2_gated.zip...")
    shown_map_df = pd.DataFrame({
        "flag_id": labeled_df["flag_id"],
        "segment_id": labeled_df["segment_id"],
        "source": labeled_df["source"],
        "true_label": labeled_df["label"],
        "shown": lgb_shown.astype(bool),
        "threshold_baseline_shown": thresh_shown.astype(bool),
        "logistic_shown": lr_shown.astype(bool),
        "lightgbm_shown": lgb_shown.astype(bool),
        "split": labeled_df["split"],
    })
    shown_map_df.to_csv(OUTPUTS_DIR / "gate_shown_map_v2.csv", index=False)

    flag_to_shown = dict(zip(shown_map_df["flag_id"], shown_map_df["lightgbm_shown"]))
    gated_zip_path = OUTPUTS_DIR / "feedback_v2_gated.zip"
    with zipfile.ZipFile(FEEDBACK_ZIP, "r") as zin, zipfile.ZipFile(
        gated_zip_path, "w", compression=zipfile.ZIP_DEFLATED
    ) as zout:
        for item in zin.infolist():
            if item.filename.endswith(".json"):
                rec = json.loads(zin.read(item.filename).decode("utf-8"))
                if rec.get("source") != "human":
                    for fl in rec.get("feedback", []):
                        fid = fl.get("flag_id")
                        if fid in flag_to_shown:
                            fl["shown"] = bool(flag_to_shown[fid])
                zout.writestr(item.filename, json.dumps(rec, ensure_ascii=False))
            else:
                zout.writestr(item, zin.read(item.filename))

    print(f"Done! Created {gated_zip_path} ({round(gated_zip_path.stat().st_size / (1024*1024), 2)} MB)")


if __name__ == "__main__":
    run_v2_gate()
