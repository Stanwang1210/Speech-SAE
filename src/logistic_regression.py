import sys
import os
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score
from utils.logger import setup_logger
# 1) Load feature (N, D)
data_dir = sys.argv[1]
expdir = sys.argv[2]
train_tag = "logistic_train"
test_tag = 'test'

if expdir.endswith('reference'):
    os.makedirs(expdir, exist_ok=True)
    codec_name = expdir.split('/')[-1].split('_reference')[0]
    train_vals_path = f"{data_dir}/{train_tag}/codec/{codec_name}/packed_data.pt"
    test_vals_path = f"{data_dir}/{test_tag}/codec/{codec_name}/packed_data.pt"
    train_ids_path = train_vals_path
    test_ids_path = test_vals_path
    
    train_vals = torch.load(train_vals_path, map_location="cpu")
    test_vals = torch.load(test_vals_path, map_location="cpu")
    X_train, train_ids = train_vals['data_list'], train_vals['ids']
    X_test, test_ids = test_vals['data_list'], test_vals['ids']
    X_train = torch.cat(X_train, dim=0).numpy() # shape: (N, D)
    X_test = torch.cat(X_test, dim=0).numpy() # shape: (N, D)
    
else:
    train_vals_path = f"{expdir}/activations/{train_tag}/vals.npy"
    train_ids_path = f"{expdir}/activations/{train_tag}/ids.npy"

    test_vals_path = f"{expdir}/activations/{test_tag}/vals.npy"
    test_ids_path = f"{expdir}/activations/{test_tag}/ids.npy"

    X_train = np.load(train_vals_path)  # shape: (N, D) 
    train_ids = np.load(train_ids_path)  # shape: (N,)
    X_test = np.load(test_vals_path)
    test_ids = np.load(test_ids_path)


logger = setup_logger(log_dir=expdir, log_file="logistic_regression.log")
train_label_path = f'{data_dir}/{train_tag}/attr_accent'
test_label_path = f'{data_dir}/{test_tag}/attr_accent'


labels = {}
eng_accent = set(['English', 'Scottish', 'Welsh', 'Northern Irish'])
other_accent = set([
    "Germanic",
    "Romance Slavic", 
    "Semitic",
    "Oceania",
    "South Africa",
    "East Asia",
    "Southeast Asia",
    "South Asia",
    "Other"
])
classified_accent = other_accent if data_dir.endswith("_other") else eng_accent

with open(train_label_path, "r") as f_train, open(test_label_path, "r") as f_test:
    lines = f_train.readlines()
    for line in lines:
        index, accent = line.strip().split(maxsplit=1)
        if accent == "North America":
            labels[index] = 0
        elif accent in classified_accent:
            labels[index] = 1
        else:
            raise ValueError(f"Unknown accent: {accent}, not in classified_accent set {classified_accent}")
        
    lines = f_test.readlines()
    for line in lines:
        index, accent = line.strip().split(maxsplit=1)
        if accent == "North America":
            labels[index] = 0
        elif accent in classified_accent:
            labels[index] = 1
        else:
            raise ValueError(f"Unknown accent: {accent}, not in classified_accent set {classified_accent}")
    
y_train = np.array([labels[id] for id in train_ids]).astype(np.int64)  # shape: (N,)
assert X_train.shape[0] == y_train.shape[0], f"{X_train.shape[0]} vs {y_train.shape[0]}"

# 3) Data Split

y_test = np.array([labels[id] for id in test_ids]).astype(np.int64)
assert X_test.shape[0] == y_test.shape[0], f"{X_test.shape[0]} vs {y_test.shape[0]}"

# 4) Logistic Regression with 5 random seeds
seeds = np.random.randint(0, 1000000, size=5).tolist()
results = []
reports = []
coef_list = []
intercept_list = []

for seed in seeds:
    np.random.seed(seed)
    clf = Pipeline(
        steps=[
            ("lr", LogisticRegression(
                max_iter=3000,
                solver="liblinear",       
                n_jobs=-1,
                dual=True,
                random_state=seed,
            )),
        ]
    )

    # 5) 訓練
    clf.fit(X_train, y_train)

    lr_model = clf.named_steps["lr"]
    coef_list.append(lr_model.coef_.copy())
    intercept_list.append(lr_model.intercept_.copy())

    # 6) evaluation
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')

    results.append({
        "seed": seed,
        "acc": acc,
        "f1": f1,
        "precision": precision,
        "recall": recall,
    })
    reports.append((seed, classification_report(y_test, y_pred, digits=4)))

accs = np.array([r["acc"] for r in results], dtype=np.float64)
f1s = np.array([r["f1"] for r in results], dtype=np.float64)
precisions = np.array([r["precision"] for r in results], dtype=np.float64)
recalls = np.array([r["recall"] for r in results], dtype=np.float64)

with open(f"{expdir}/logistic_regression_metrics.csv", "w") as f:
    f.write("seed,Test Accuracy,F1 Score,Precision,Recall\n")
    for r in results:
        f.write(f'{r["seed"]},{r["acc"]:.4f},{r["f1"]:.4f},{r["precision"]:.4f},{r["recall"]:.4f}\n')
    f.write(f"mean,{accs.mean():.4f},{f1s.mean():.4f},{precisions.mean():.4f},{recalls.mean():.4f}\n")
    f.write(f"std,{accs.std():.4f},{f1s.std():.4f},{precisions.std():.4f},{recalls.std():.4f}\n")

logger.info(f"expdir: {expdir}")
logger.info(f"Train vals path: {train_vals_path}")
logger.info(f"Train ids path: {train_ids_path}\n")
logger.info(f"Train label path: {train_label_path}\n")
logger.info(f"Test vals path: {test_vals_path}\n")
logger.info(f"Test ids path: {test_ids_path}\n")
logger.info(f"Test label path: {test_label_path}\n")
logger.info(f"X train shape: {X_train.shape}, y train shape: {y_train.shape}\n")
logger.info(f"X test shape: {X_test.shape}, y test shape: {y_test.shape}\n")
logger.info(f"seeds: {seeds}\n")
logger.info(f"Classified accent: {classified_accent}\n\n")
logger.info(f"Accuracy mean/std: {accs.mean():.4f}/{accs.std():.4f}\n")
logger.info(f"F1 mean/std: {f1s.mean():.4f}/{f1s.std():.4f}\n")
logger.info(f"Precision mean/std: {precisions.mean():.4f}/{precisions.std():.4f}\n")
logger.info(f"Recall mean/std: {recalls.mean():.4f}/{recalls.std():.4f}\n\n")

for (seed, report), coef, intercept in zip(reports, coef_list, intercept_list):
    logger.info(f"===== seed {seed} =====\n")
    logger.info(f"coef shape: {coef.shape}\n")
    logger.info(f"intercept shape: {intercept.shape}\n")
    logger.info(f"Coef: {coef}\n")
    logger.info(f"intercept: {intercept}\n")
    logger.info("Classification Report:\n")
    logger.info(report)
    logger.info("\n")
    
logger.info("Logistic regression evaluation completed.\n")