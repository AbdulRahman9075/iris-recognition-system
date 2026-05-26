import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")          
import matplotlib.pyplot as plt
import cv2
from preprocessing import isolate_iris
import tensorflow as tf
from keras.models import load_model
from keras.utils import register_keras_serializable
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_curve, auc, confusion_matrix
)
import random

MODEL_PATH      = "src/models/siamese_model.keras"
PROCESSED_DIR   = "data/processed"
RESULTS_DIR     = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

#kerasobjects
@register_keras_serializable()
def euclidean_distance(vectors):
    """Euclidean distance: D(A,B) = sqrt(sum((A_i - B_i)^2))"""
    x, y = vectors
    return tf.sqrt(tf.reduce_sum(tf.square(x - y), axis=1, keepdims=True))

@register_keras_serializable()
def l2_normalize(x):
    """L2 normalize a tensor along the last axis"""
    return tf.math.l2_normalize(x, axis=1)

@register_keras_serializable()
def contrastive_loss(y_true, y_pred):
    margin = 1.0
    square_pred   = tf.square(y_pred)
    margin_square = tf.square(tf.maximum(margin - y_pred, 0))
    return tf.reduce_mean(y_true * square_pred + (1 - y_true) * margin_square)

#loadmodel
def load_trained_model(model_path=MODEL_PATH):
    """Load the trained Siamese model and extract the base (embedding) network."""
    if not os.path.exists(model_path):
        print(f"[ERROR] Model not found at {model_path}")
        print("        Please train the model first using: python src/model.py")
        sys.exit(1)

    print(f"[INFO] Loading model from: {model_path}")
    model = load_model(
        model_path,
        custom_objects={
            "contrastive_loss":   contrastive_loss,
            "euclidean_distance": euclidean_distance
        }
    )
    base_network = model.get_layer("base_network")
    print(f"[INFO] Model loaded. Base network output shape: {base_network.output_shape}")
    return base_network

#loaddataset
def load_dataset(processed_dir=PROCESSED_DIR):
    """Load all processed grayscale images and their identity labels."""
    X, y = [], []
    label_map   = {}
    label_counter = 0

    if not os.path.exists(processed_dir):
        print(f"[ERROR] Processed directory not found: {processed_dir}")
        sys.exit(1)

    person_dirs = sorted([
        d for d in os.listdir(processed_dir)
        if os.path.isdir(os.path.join(processed_dir, d))
    ])

    if not person_dirs:
        print("[ERROR] No person directories found.")
        sys.exit(1)

    print(f"[INFO] Found {len(person_dirs)} identities.")

    for person_name in person_dirs:
        person_path = os.path.join(processed_dir, person_name)
        images = [
            f for f in os.listdir(person_path)
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))
        ]
        if not images:
            continue

        label_map[str(label_counter)] = person_name
        for img_name in images:
            img_path = os.path.join(person_path, img_name)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            # Apply iris isolation before evaluation
            img_isolated = isolate_iris(img)
            img = cv2.resize(img_isolated, (128, 128))
            img = img / 255.0
            X.append(img)
            y.append(label_counter)
        label_counter += 1

    X = np.array(X).reshape(-1, 128, 128, 1)
    y = np.array(y)
    print(f"[INFO] Dataset loaded: {len(X)} images, {len(label_map)} identities.")
    return X, y, label_map
#pairs
def create_eval_pairs(X, y, n_pairs_per_class=10):
    """
    Create a balanced set of genuine (same person) and impostor (different person) pairs
    for threshold-independent evaluation.

    Returns:
        pairs_A, pairs_B : image arrays
        labels           : 1 = genuine, 0 = impostor
    """
    pairs_A, pairs_B, labels = [], [], []
    unique_classes  = np.unique(y)
    class_indices   = {cls: np.where(y == cls)[0] for cls in unique_classes}

    for class_id in unique_classes:
        indices = class_indices[class_id]
        if len(indices) < 2:
            continue

        #ppairs
        for _ in range(n_pairs_per_class):
            i, j = random.sample(list(indices), 2)
            pairs_A.append(X[i])
            pairs_B.append(X[j])
            labels.append(1)

        #npairs
        other_classes = [c for c in unique_classes if c != class_id]
        if not other_classes:
            continue
        for _ in range(n_pairs_per_class):
            neg_class = random.choice(other_classes)
            neg_indices = class_indices[neg_class]
            i = random.choice(list(indices))
            j = random.choice(list(neg_indices))
            pairs_A.append(X[i])
            pairs_B.append(X[j])
            labels.append(0)

    pairs_A = np.array(pairs_A)
    pairs_B = np.array(pairs_B)
    labels  = np.array(labels)

    # Shuffle
    idx = np.random.permutation(len(labels))
    print(f"[INFO] Evaluation pairs: {np.sum(labels)} genuine, {np.sum(1-labels)} impostor.")
    return pairs_A[idx], pairs_B[idx], labels[idx]

#distance
def compute_distances(base_network, pairs_A, pairs_B):
    print("[INFO] Generating embeddings for evaluation pairs...")
    emb_A = base_network.predict(pairs_A, verbose=0)
    emb_B = base_network.predict(pairs_B, verbose=0)
    distances = np.linalg.norm(emb_A - emb_B, axis=1)
    print(f"[INFO] Distance range: [{distances.min():.4f}, {distances.max():.4f}]")
    return distances

#ERR
def find_optimal_threshold(distances, labels):
    thresholds = np.linspace(distances.min(), distances.max(), 500)
    far_list, frr_list = [], []

    genuine_mask  = labels == 1
    impostor_mask = labels == 0

    for t in thresholds:
        predicted_match = distances < t

        # FAR
        fp  = np.sum(predicted_match  & impostor_mask)
        tn  = np.sum(~predicted_match & impostor_mask)
        far = fp / (fp + tn) if (fp + tn) > 0 else 0.0

        # FRR
        fn  = np.sum(~predicted_match & genuine_mask)
        tp  = np.sum(predicted_match  & genuine_mask)
        frr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

        far_list.append(far)
        frr_list.append(frr)

    far_arr = np.array(far_list)
    frr_arr = np.array(frr_list)

    # EER
    diff        = np.abs(far_arr - frr_arr)
    eer_idx     = np.argmin(diff)
    eer         = (far_arr[eer_idx] + frr_arr[eer_idx]) / 2.0
    opt_threshold = thresholds[eer_idx]

    print(f"\n{'='*55}")
    print(f"  EQUAL ERROR RATE (EER) ANALYSIS")
    print(f"{'='*55}")
    print(f"  Optimal Threshold : {opt_threshold:.4f}")
    print(f"  EER               : {eer * 100:.2f}%")
    print(f"  FAR at EER        : {far_arr[eer_idx]*100:.2f}%")
    print(f"  FRR at EER        : {frr_arr[eer_idx]*100:.2f}%")
    print(f"{'='*55}\n")

    return opt_threshold, eer, thresholds, far_arr, frr_arr

#metrics
def compute_classification_metrics(distances, labels, threshold):
    """
    At the chosen optimal threshold, compute:
        Accuracy, Precision, Recall, F1-Score, Confusion Matrix
    """
    predictions = (distances < threshold).astype(int)

    acc  = accuracy_score(labels, predictions)
    prec = precision_score(labels, predictions, zero_division=0)
    rec  = recall_score(labels, predictions, zero_division=0)
    f1   = f1_score(labels, predictions, zero_division=0)
    cm   = confusion_matrix(labels, predictions)

    print(f"{'='*55}")
    print(f"  CLASSIFICATION METRICS @ Threshold = {threshold:.4f}")
    print(f"{'='*55}")
    print(f"  Accuracy  : {acc  * 100:.2f}%")
    print(f"  Precision : {prec * 100:.2f}%")
    print(f"  Recall    : {rec  * 100:.2f}%")
    print(f"  F1-Score  : {f1   * 100:.2f}%")
    print(f"\n  Confusion Matrix:")
    print(f"    TN={cm[0,0]:4d}  FP={cm[0,1]:4d}")
    print(f"    FN={cm[1,0]:4d}  TP={cm[1,1]:4d}")
    print(f"{'='*55}\n")
    return acc, prec, rec, f1, cm, predictions

#rocauc
def compute_roc(distances, labels):
    """
    A pair is "positive" (genuine) when distance is SMALL.
    sklearn expects higher scores → more positive, so we negate distance.
    """
    fpr, tpr, _ = roc_curve(labels, -distances)
    roc_auc     = auc(fpr, tpr)
    print(f"[INFO] AUC Score: {roc_auc:.4f}")
    return fpr, tpr, roc_auc

#distgraph
def plot_distance_distribution(distances, labels, threshold, output_dir=RESULTS_DIR):
    """
    Plot the distribution of distances for genuine and impostor pairs.
    A well-trained model will show two clearly separated bell curves.
    """
    genuine_dist  = distances[labels == 1]
    impostor_dist = distances[labels == 0]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(genuine_dist,  bins=40, alpha=0.7, color="#2ecc71", label="Genuine Pairs  (same person)",  edgecolor="white")
    ax.hist(impostor_dist, bins=40, alpha=0.7, color="#e74c3c", label="Impostor Pairs (diff person)", edgecolor="white")
    ax.axvline(threshold, color="#f39c12", linewidth=2.5, linestyle="--", label=f"Optimal Threshold = {threshold:.4f}")
    ax.set_xlabel("Euclidean Distance", fontsize=13)
    ax.set_ylabel("Count",             fontsize=13)
    ax.set_title("Distance Distribution: Genuine vs. Impostor Pairs", fontsize=15, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = os.path.join(output_dir, "distance_distribution.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[SAVED] Distance distribution → {path}")


def plot_roc_curve(fpr, tpr, roc_auc, output_dir=RESULTS_DIR):
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot(fpr, tpr, color="#3498db", linewidth=2.5, label=f"ROC Curve (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], color="#95a5a6", linestyle="--", linewidth=1.5, label="Random Classifier (AUC = 0.5)")
    ax.fill_between(fpr, tpr, alpha=0.1, color="#3498db")
    ax.set_xlabel("False Positive Rate (FAR)", fontsize=13)
    ax.set_ylabel("True Positive Rate (1 - FRR)", fontsize=13)
    ax.set_title("Receiver Operating Characteristic (ROC) Curve", fontsize=15, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = os.path.join(output_dir, "roc_curve.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[SAVED] ROC curve           → {path}")

def plot_far_frr(thresholds, far_arr, frr_arr, eer, opt_threshold, output_dir=RESULTS_DIR):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(thresholds, far_arr * 100, color="#e74c3c", linewidth=2, label="FAR (False Acceptance Rate)")
    ax.plot(thresholds, frr_arr * 100, color="#3498db", linewidth=2, label="FRR (False Rejection Rate)")
    ax.axvline(opt_threshold, color="#f39c12", linewidth=2, linestyle="--",
               label=f"EER Point  Threshold={opt_threshold:.4f}  EER={eer*100:.2f}%")
    ax.set_xlabel("Authentication Threshold", fontsize=13)
    ax.set_ylabel("Error Rate (%)",           fontsize=13)
    ax.set_title("FAR vs. FRR — Equal Error Rate Analysis", fontsize=15, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = os.path.join(output_dir, "far_frr_curve.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[SAVED] FAR/FRR curve       → {path}")

#confusionmat
def plot_confusion_matrix(cm, output_dir=RESULTS_DIR):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.colorbar(im, ax=ax)

    classes = ["Impostor (0)", "Genuine (1)"]
    tick_marks = [0, 1]
    ax.set_xticks(tick_marks);  ax.set_xticklabels(classes, fontsize=11)
    ax.set_yticks(tick_marks);  ax.set_yticklabels(classes, fontsize=11)

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]}",
                    ha="center", va="center", fontsize=14,
                    color="white" if cm[i, j] > thresh else "black")

    ax.set_ylabel("True Label",      fontsize=13)
    ax.set_xlabel("Predicted Label", fontsize=13)
    ax.set_title("Confusion Matrix", fontsize=15, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(output_dir, "confusion_matrix.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[SAVED] Confusion matrix    → {path}")


def save_report(acc, prec, rec, f1, eer, opt_threshold, roc_auc, output_dir=RESULTS_DIR):
    report = f"""
=============================================================
  IRIS RECOGNITION — ACADEMIC EVALUATION REPORT
=============================================================

  Model          : Siamese CNN with Contrastive Loss
  Embedding Dim  : 128
  Architecture   : Conv32 > BN > MP > Conv64 > BN > MP > GAP > DO > Dense128

─────────────────────────────────────────────────────────────
  BIOMETRIC METRICS
─────────────────────────────────────────────────────────────
  Equal Error Rate (EER)     : {eer*100:.2f}%
  Optimal Threshold          : {opt_threshold:.4f}

─────────────────────────────────────────────────────────────
  CLASSIFICATION METRICS  (@ Optimal Threshold)
─────────────────────────────────────────────────────────────
  Accuracy                   : {acc*100:.2f}%
  Precision                  : {prec*100:.2f}%
  Recall                     : {rec*100:.2f}%
  F1-Score                   : {f1*100:.2f}%

─────────────────────────────────────────────────────────────
  ROC ANALYSIS
─────────────────────────────────────────────────────────────
  AUC Score                  : {roc_auc:.4f}

─────────────────────────────────────────────────────────────
  GENERATED PLOTS
─────────────────────────────────────────────────────────────
  results/distance_distribution.png
  results/roc_curve.png
  results/far_frr_curve.png
  results/confusion_matrix.png
=============================================================
"""
    print(report)
    path = os.path.join(output_dir, "evaluation_report.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"[SAVED] Full report         → {path}")

#main
def run_evaluation():
    print("\n" + "="*55)
    print("  IRIS RECOGNITION — EVALUATION PIPELINE")
    print("="*55 + "\n")


    base_network = load_trained_model()
    X, y, label_map = load_dataset()

    _, X_val, _, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y if len(np.unique(y)) > 1 else None)


    pairs_A, pairs_B, labels = create_eval_pairs(X_val, y_val, n_pairs_per_class=15)

    distances = compute_distances(base_network, pairs_A, pairs_B)

    opt_threshold, eer, thresholds, far_arr, frr_arr = find_optimal_threshold(distances, labels)

    acc, prec, rec, f1, cm, _ = compute_classification_metrics(distances, labels, opt_threshold)

    fpr, tpr, roc_auc = compute_roc(distances, labels)

    plot_distance_distribution(distances, labels, opt_threshold)
    plot_roc_curve(fpr, tpr, roc_auc)
    plot_far_frr(thresholds, far_arr, frr_arr, eer, opt_threshold)
    plot_confusion_matrix(cm)

    save_report(acc, prec, rec, f1, eer, opt_threshold, roc_auc)

    print("\n[DONE] Evaluation complete. All results saved to the 'results/' folder.\n")

if __name__ == "__main__":
    run_evaluation()