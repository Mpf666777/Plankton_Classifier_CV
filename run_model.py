"""
run_model.py - runs the trained plankton classifier on a folder of images and prints the macro F1.

Run:  python run_model.py IMAGE_DIR GROUND_TRUTH_CSV
Needs in the same folder: feature_extractor.py and trained_model.pkl (it also holds the ResNet weights)
Output: prints macro F1 + runtime, and saves predictions.csv (headerless `uuid,label`, same format
as testset_predictions.csv) in the folder it is run from.

Differences from the given pseudo-code:
  - feature_extractor is imported first (it loads torch, which has to come before sklearn on macOS)
  - trained_model.pkl is a dict: "both" (hand + deep), "hand" (backup) and "classes"
  - prediction uses test-time augmentation: the 3 views of each image are scored and added up
  - if the deep features fail, the hand-only model is used so the script still finishes
  - the predictions are also saved to predictions.csv (the brief asks for a list of predictions)
Command line, timer, F1 computation and the two prints are the same as the pseudo-code.
"""
# Our module first: it imports torch
from feature_extractor import extract_features, hand_features, predict_tta

import argparse
import csv
import time
from pathlib import Path

import joblib
from sklearn.metrics import f1_score

SCRIPT_DIR = Path(__file__).resolve().parent
MODEL_PATH = SCRIPT_DIR / "trained_model.pkl"     # relative to this script


def list_images(image_dir):
    # Every file in the directory, sorted by filename.
    return sorted(f for f in Path(image_dir).iterdir() if f.is_file())


def read_ground_truth(path):
    # Returns {uuid: numeric_label} from a headerless `uuid,numeric_label` CSV.
    with open(path, newline="") as f:
        return {uuid: int(label) for uuid, label in csv.reader(f)}


def predict_with_deep(saved, image_paths):
    """Main model: hand + deep features, 3 views per image."""
    features = extract_features(image_paths)          # (N, 6324)

    # Split each row back into its 3 views
    n_images = features.shape[0]
    views = features.reshape(n_images, 3, -1)         # (N, 3, 2108)

    return predict_tta(saved["both"], views)          # labels 0-19


def predict_hand_only(saved, image_paths):
    """Backup model: only the 60 hand features (no ResNet)."""
    paths = [str(p) for p in image_paths]
    hand, _ = hand_features(paths)                    # (N, 3, 60)
    return predict_tta(saved["hand"], hand)


def save_predictions(image_paths, labels, out_file="predictions.csv"):
    """Headerless `uuid,label` rows, same format as testset_predictions.csv."""
    with open(out_file, "w", newline="") as f:
        writer = csv.writer(f)
        for path, label in zip(image_paths, labels):
            writer.writerow([path.stem, int(label)])   # uuid = filename without extension


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image_dir", help="directory of images to classify")
    parser.add_argument("ground_truth", help="CSV of true `uuid,numeric_label` rows")
    args = parser.parse_args()

    start = time.perf_counter()

    # 1. Images and trained model
    image_paths = list_images(args.image_dir)
    saved = joblib.load(MODEL_PATH)

    # 2. Predict (fall back to hand-only if the deep part breaks)
    try:
        predicted_labels = predict_with_deep(saved, image_paths)
    except Exception as e:
        print(f"WARNING: deep features failed ({e}), using hand-only model")
        predicted_labels = predict_hand_only(saved, image_paths)

    # Save them before scoring, so the list exists even if the scoring fails
    save_predictions(image_paths, predicted_labels)

    # 3. Score against the ground truth, matching images by uuid.
    truth = read_ground_truth(args.ground_truth)
    true_labels = [truth[path.stem] for path in image_paths]
    print(f"macro F1: {f1_score(true_labels, predicted_labels, average='macro'):.4f}")

    print(f"runtime: {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
