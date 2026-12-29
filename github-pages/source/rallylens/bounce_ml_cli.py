"""Train and run the event classifier. Run with python -m rallylens.bounce_ml_cli."""
import argparse
from bisect import bisect_left, bisect_right
import csv
import json
from pathlib import Path

from .bounce_ml import CLASSES, event_centers, make_features


def read_track(path):
    data = json.loads(Path(path).read_text())
    data["points"].sort(key=lambda p: p["frame"])
    data["_frames"] = [p["frame"] for p in data["points"]]
    return data, list(event_centers(data["frame_count"], data["fps"]))


def extract(args):
    import cv2
    from .tracknet import track_ball_tracknet
    cap = cv2.VideoCapture(args.video)
    try:
        if not cap.isOpened():
            raise ValueError("Cannot open video")
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()
    if fps <= 0 or count <= 0:
        raise ValueError("Invalid video metadata")
    points = track_ball_tracknet(args.video, 0, duration=count / fps)
    dest = Path(args.output)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(dict(fps=fps, width=width, height=height,
                                   frame_count=count, points=points)))
    print(f"Saved {dest}")


def feature(data, frame):
    radius = max(3, round(data["fps"] * 0.20))
    frames = data["_frames"]
    window = data["points"][bisect_left(frames, frame - radius):bisect_right(frames, frame + radius)]
    return make_features(window, frame, data["fps"], data["width"], data["height"])


def load_examples(manifest):
    import pandas as pd
    base = Path(manifest).resolve().parent
    features, labels, groups, metadata = [], [], [], []
    with open(manifest, newline="") as handle:
        for clip_id, row in enumerate(csv.DictReader(handle)):
            data, centers = read_track(base / row["track"])
            start, end = int(row["start_frame"]), int(row["end_frame"])
            if not 0 <= start <= end < data["frame_count"]:
                raise ValueError("Invalid reviewed frame range")
            with open(base / row["labels"], newline="") as label_file:
                events = [(int(e["frame"]), e["type"].strip()) for e in csv.DictReader(label_file)]
            if any(t not in (*CLASSES, "unsure") for _, t in events):
                raise ValueError("Labels must be bounce, racket, other, or unsure")
            tolerance = max(1, round(data["fps"] * 0.04))
            for center in centers:
                if not start <= center <= end:
                    continue
                near = sorted((abs(f - center), f, t) for f, t in events if abs(f - center) <= tolerance)
                if near and (near[0][2] == "unsure" or
                             any(d == near[0][0] and t != near[0][2] for d, _, t in near)):
                    continue
                label = near[0][2] if near else "other"
                features.append(feature(data, center))
                labels.append(label)
                groups.append(row["group"])
                metadata.append((clip_id, center, near[0][1] if near else None, tolerance, data["fps"]))
    if not features:
        raise ValueError("No reviewed examples")
    return pd.DataFrame(features), pd.Series(labels), pd.Series(groups), metadata


def select_events(centers, probabilities, classes, fps, threshold=0.6):
    """Apply identical per-class suppression in evaluation and inference."""
    events = []
    for i, label in enumerate(classes):
        if label == "other":
            continue
        accepted = []
        for j in sorted(range(len(centers)), key=lambda j: -probabilities[j, i]):
            score = float(probabilities[j, i])
            if score < threshold:
                break
            if any(abs(centers[j] - f) < fps * 0.18 for f in accepted):
                continue
            accepted.append(centers[j])
            events.append((centers[j], label, score))
    return sorted(events)


def event_report(indices, probabilities, classes, y, metadata):
    """Match predictions to annotated events within the label tolerance."""
    from collections import defaultdict
    clips = defaultdict(list)
    for j, index in enumerate(indices):
        clip, center, truth, tolerance, fps = metadata[index]
        clips[clip].append((center, truth, tolerance, fps, y.iloc[index], probabilities[j]))
    totals = {label: [0, 0, 0] for label in ("bounce", "racket")}
    for rows in clips.values():
        centers = [r[0] for r in rows]
        tolerance, fps = rows[0][2:4]
        import numpy as np
        predictions = select_events(centers, np.array([r[5] for r in rows]), classes, fps)
        for label in totals:
            truth = {r[1] for r in rows if r[4] == label and r[1] is not None}
            predicted = [f for f, t, _ in predictions if t == label]
            pairs = sorted((abs(p-t), p, t) for p in predicted for t in truth if abs(p-t) <= tolerance)
            used_p, used_t = set(), set()
            for _, p, t in pairs:
                if p not in used_p and t not in used_t:
                    used_p.add(p)
                    used_t.add(t)
            tp = len(used_t)
            totals[label][0] += tp
            totals[label][1] += len(predicted) - tp
            totals[label][2] += len(truth) - tp
    for label, (tp, fp, fn) in totals.items():
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        f1 = 2 * precision * recall / max(1e-12, precision + recall)
        print(f"Event {label}: precision={precision:.3f} recall={recall:.3f} F1={f1:.3f} TP={tp} FP={fp} FN={fn}")


def train(args):
    from catboost import CatBoostClassifier
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.metrics import classification_report, confusion_matrix, average_precision_score
    from sklearn.preprocessing import label_binarize
    import numpy as np
    x, y, groups, metadata = load_examples(args.manifest)
    if groups.nunique() < 3:
        raise ValueError("Need at least three independent recording groups for train/validation/test")
    train_idx, test_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42).split(x, y, groups))
    remaining = groups.iloc[train_idx]
    if remaining.nunique() < 2:
        raise ValueError("Need at least two groups after holding out test")
    a, b = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=43).split(x.iloc[train_idx], groups=remaining))
    tr, va = train_idx[a], train_idx[b]
    for name, idx in (("train", tr), ("validation", va), ("test", test_idx)):
        print(name, "groups:", groups.iloc[idx].nunique(), "labels:", y.iloc[idx].value_counts().to_dict())
        if set(y.iloc[idx]) != set(CLASSES):
            raise ValueError(f"{name} lacks a class. Add independent labeled recordings or revise grouping.")
    model = CatBoostClassifier(loss_function="MultiClass", iterations=800, depth=6,
                               learning_rate=0.05, random_seed=42, auto_class_weights="Balanced",
                               verbose=100, allow_writing_files=False)
    model.fit(x.iloc[tr], y.iloc[tr], eval_set=(x.iloc[va], y.iloc[va]), early_stopping_rounds=80)
    pred = model.predict(x.iloc[test_idx]).ravel()
    prob = model.predict_proba(x.iloc[test_idx])
    print(classification_report(y.iloc[test_idx], pred, labels=list(CLASSES), zero_division=0))
    print("Confusion matrix order:", CLASSES, "\n", confusion_matrix(y.iloc[test_idx], pred, labels=list(CLASSES)))
    for i, label in enumerate(model.classes_):
        print(label, "average precision:", round(average_precision_score(np.asarray(y.iloc[test_idx]) == label, prob[:, i]), 4))
    event_report(test_idx, prob, model.classes_, y, metadata)
    model.save_model(args.model)
    print("Saved", args.model)


def predict(args):
    import pandas as pd
    from catboost import CatBoostClassifier
    model = CatBoostClassifier()
    model.load_model(args.model)
    data, centers = read_track(args.track)
    x = pd.DataFrame([feature(data, f) for f in centers])
    probabilities = model.predict_proba(x[model.feature_names_])
    events = [dict(frame=f, time_seconds=f / data["fps"], type=label, probability=score)
              for f, label, score in select_events(centers, probabilities, model.classes_, data["fps"], args.threshold)]
    pd.DataFrame(sorted(events, key=lambda e: e["frame"]),
                 columns=["frame", "time_seconds", "type", "probability"]).to_csv(args.output, index=False)
    print("Saved", args.output)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("extract")
    p.add_argument("video")
    p.add_argument("output")
    p.set_defaults(func=extract)
    p = sub.add_parser("train")
    p.add_argument("manifest")
    p.add_argument("model")
    p.set_defaults(func=train)
    p = sub.add_parser("predict")
    p.add_argument("track")
    p.add_argument("model")
    p.add_argument("output")
    p.add_argument("--threshold", type=float, default=0.6)
    p.set_defaults(func=predict)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
