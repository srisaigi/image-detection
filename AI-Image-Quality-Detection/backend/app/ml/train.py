import os
import glob
import cv2
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_recall_fscore_support
import json
from pathlib import Path
import sys
import matplotlib.pyplot as plt

sys.path.append(str(Path(__file__).resolve().parents[2]))
from app.services.feature_extraction import extract_features

DATA_DIR = Path(__file__).resolve().parents[3] / "dataset"
MODEL_OUT = Path(__file__).resolve().parent / "trained_model.pkl"
REPORT_OUT = Path(__file__).resolve().parent / "training_report.json"
PLOT_OUT = Path(__file__).resolve().parent / "confusion_matrix.png"

def load_dataset():
    X = []
    y = []
    classes = {"ACCEPTABLE":0, "DEGRADED":1, "DEFECTIVE":2}
    for cls_name, label in classes.items():
        p = DATA_DIR / cls_name
        if not p.exists():
            continue
        for f in p.glob("*.jpg"):
            img = cv2.imread(str(f))
            if img is None:
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            feats = extract_features(img)
            vec = [feats[k] for k in ["sharpness","brightness","contrast","noise","entropy","edge_density","saturation_mean","saturation_var","dark_ratio","bright_ratio"]]
            X.append(vec)
            y.append(label)
    return np.array(X), np.array(y)

def plot_confusion(cm, classes):
    plt.figure(figsize=(5,4))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion matrix')
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)
    thresh = cm.max() / 2.
    for i, j in np.ndindex(cm.shape):
        plt.text(j, i, int(cm[i, j]), horizontalalignment="center", color="white" if cm[i, j] > thresh else "black")
    plt.tight_layout()
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.savefig(str(PLOT_OUT))
    plt.close()

def main():
    X, y = load_dataset()
    if len(X) == 0:
        print("No training data found in dataset/. Create dataset/ACCEPTABLE,DEGRADED,DEFECTIVE with images.")
        return
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y if len(np.unique(y))>1 else None, random_state=42)
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)

    acc = accuracy_score(y_test, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, preds, average='weighted', zero_division=0)
    cm = confusion_matrix(y_test, preds)

    report = {
        "accuracy": float(acc),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test))
    }
    with open(str(REPORT_OUT), 'w') as fh:
        json.dump(report, fh, indent=2)

    print(json.dumps(report, indent=2))
    print("Confusion Matrix:\n", cm)

    joblib.dump(clf, str(MODEL_OUT))
    plot_confusion(cm, ['ACCEPTABLE','DEGRADED','DEFECTIVE'])
    print("Model saved to", MODEL_OUT)
    print("Report saved to", REPORT_OUT)

if __name__ == '__main__':
    main()
