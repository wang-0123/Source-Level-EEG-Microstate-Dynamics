"""Nested classification from precomputed fold-specific microstate features.

Each fold must use features derived exclusively from its training templates.
The supplied partitions are retained without resampling.
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
)
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.model_selection import ParameterGrid
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
except ImportError:
    torch = None
    nn = None
    DataLoader = None
    TensorDataset = None


N_FEATURES = 35
TASKS = {
    "four_class": ("1", "2", "3", "4"),
    "three_class": ("2", "3", "4"),
}
CLASS_NAMES = {
    "1": "HC",
    "2": "Mild",
    "3": "Moderate",
    "4": "Severe",
}
MODELS = ("SVM", "KNN", "RF", "LR", "ResNet")

SVM_GRID = [
    {"model__kernel": ["linear"], "model__C": [0.01, 0.1, 1, 10, 100]},
    {
        "model__kernel": ["rbf"],
        "model__C": [0.01, 0.1, 1, 10, 100],
        "model__gamma": ["scale", 0.001, 0.01, 0.1, 1],
    },
]
KNN_GRID = {
    "model__n_neighbors": [1, 3, 5, 7, 9, 11, 15],
    "model__weights": ["uniform", "distance"],
}
RF_GRID = {
    "n_estimators": [300, 600],
    "max_depth": [None, 5, 10],
}
LR_GRID = {"model__C": [0.01, 0.1, 1, 10, 100]}
RESNET_GRID = {
    "learning_rate": [1e-4, 5e-4, 1e-3],
    "weight_decay": [1e-5, 1e-4, 1e-3],
    "dropout": [0.1, 0.3, 0.5],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Nested classification using partition-specific microstate features."
    )
    parser.add_argument(
        "--source-data", "--four-class-source-data",
        dest="source_data",
        default="microstate_label/classification.xlsx",
        help="Source-level features for HC, Mild, Moderate, and Severe.",
    )
    parser.add_argument(
        "--scalp-data", "--four-class-scalp-data",
        dest="scalp_data",
        default="microstate_label/eeg_classification.xlsx",
        help="Scalp-level features for HC, Mild, Moderate, and Severe.",
    )
    parser.add_argument(
        "--three-class-source-data", "--source-data-three-class",
        dest="three_class_source_data",
        default="microstate_label/classification_three_class.xlsx",
        help="Source-level features derived from patient-only training templates.",
    )
    parser.add_argument(
        "--three-class-scalp-data", "--scalp-data-three-class",
        dest="three_class_scalp_data",
        default="microstate_label/eeg_classification_three_class.xlsx",
        help="Scalp-level features derived from patient-only training templates.",
    )
    parser.add_argument(
        "--fold-manifest",
        default=None,
        help=(
            "Optional existing nested split manifest with repeat, outer_fold, "
            "inner_fold (0 for outer), subject_id, true_label, and partition."
        ),
    )
    parser.add_argument(
        "--three-class-fold-manifest",
        default=None,
        help=(
            "Optional existing nested manifest for the patient-only task."
        ),
    )
    parser.add_argument(
        "--sheet-pattern",
        default="R{repeat}_F{fold}",
        help="Outer sheet name; supports {repeat}, {fold}, and {task}.",
    )
    parser.add_argument(
        "--inner-sheet-pattern",
        default="R{repeat}_F{fold}_I{inner_fold}",
        help="Inner sheet name; supports {repeat}, {fold}, {inner_fold}, and {task}.",
    )
    parser.add_argument(
        "--output-dir",
        default="manuscript_ml_nested_results",
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=tuple(TASKS),
        default=list(TASKS),
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=MODELS,
        default=list(MODELS),
    )
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--outer-splits", type=int, default=5)
    parser.add_argument("--inner-splits", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--resnet-epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def normalize(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.strip()
        .str.replace(r"^([+-]?\d+)\.0+$", r"\1", regex=True)
    )


def subject_sort_key(value: str) -> tuple[int, int | str]:
    return (
        (0, int(value))
        if value.lstrip("+-").isdigit()
        else (1, value)
    )


def read_manifest(path: str, task: str) -> pd.DataFrame:
    manifest_path = Path(path)
    if manifest_path.suffix.lower() == ".csv":
        frame = pd.read_csv(manifest_path, dtype={"subject_id": str})
    else:
        frame = pd.read_excel(manifest_path, dtype={"subject_id": str})
    frame.columns = frame.columns.astype(str).str.strip().str.lower()
    required = {
        "repeat", "outer_fold", "inner_fold",
        "subject_id", "true_label", "partition",
    }
    if not required.issubset(frame.columns):
        raise ValueError(f"Nested manifest must contain {sorted(required)}.")
    if "task" in frame.columns:
        frame = frame.loc[frame["task"] == task].copy()
    frame["subject_id"] = normalize(frame["subject_id"])
    frame["true_label"] = normalize(frame["true_label"])
    frame = frame.loc[frame["true_label"].isin(TASKS[task])].copy()
    for column in ("repeat", "outer_fold", "inner_fold"):
        values = pd.to_numeric(frame[column], errors="raise")
        if values.isna().any() or (values % 1 != 0).any():
            raise ValueError(f"Invalid manifest column: {column}")
        frame[column] = values.astype(int)
    frame["partition"] = normalize_partition(frame["partition"])
    if frame["subject_id"].isin(["", "nan"]).any():
        raise ValueError("Invalid subject ID in manifest.")
    keys = ["repeat", "outer_fold", "inner_fold", "subject_id"]
    if frame.empty or frame.duplicated(keys).any():
        raise ValueError("Empty manifest or duplicate subject assignments.")
    return frame


def normalize_partition(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().replace({
        "training": "train", "testing": "test",
        "val": "validation", "valid": "validation",
    })


def load_sheet(
    workbook: pd.ExcelFile, sheet: str, labels: tuple[str, ...]
) -> pd.DataFrame:
    path = workbook.io
    frame = pd.read_excel(workbook, sheet_name=sheet, header=None, dtype=object)
    if frame.empty or frame.shape[1] < N_FEATURES + 2:
        raise ValueError(f"{path}/{sheet}: expected 35 features, label and subject ID.")
    first = frame.iloc[0]
    has_header = (
        str(first.iloc[N_FEATURES]).strip().lower()
        in {"label", "class", "true_label", "group", "class_label"}
        or str(first.iloc[N_FEATURES + 1]).strip().lower()
        in {"subject_id", "subject", "id"}
        or (
            pd.to_numeric(first.iloc[:N_FEATURES], errors="coerce").isna().all()
            and str(first.iloc[N_FEATURES]).strip() not in labels
        )
    )
    if has_header:
        frame = frame.iloc[1:].reset_index(drop=True)
    features = frame.iloc[:, :N_FEATURES].apply(pd.to_numeric, errors="coerce")
    class_labels = normalize(frame.iloc[:, N_FEATURES])
    subject_ids = normalize(frame.iloc[:, N_FEATURES + 1])
    valid = (
        np.isfinite(features.to_numpy(dtype=float)).all(axis=1)
        & class_labels.isin(labels)
        & ~subject_ids.isin(["", "nan", "None", "<NA>"])
    )
    if frame.empty or not valid.all():
        raise ValueError(f"{path}/{sheet}: invalid features, labels or subject IDs.")
    table = features.copy()
    table.columns = [f"x{i}" for i in range(N_FEATURES)]
    table["label"] = class_labels.to_numpy()
    table["subject_id"] = subject_ids.to_numpy()
    if frame.shape[1] > N_FEATURES + 2:
        partition = normalize_partition(frame.iloc[:, N_FEATURES + 2])
        if not partition.isin(["train", "validation", "test"]).all():
            raise ValueError(f"{path}/{sheet}: invalid partition in column 38.")
        table["partition"] = partition.to_numpy()
    if table["subject_id"].duplicated().any():
        raise ValueError(f"{path}/{sheet}: duplicate subject IDs.")
    return table.set_index("subject_id")


def load_partitioned_fold(
    workbook: pd.ExcelFile,
    sheet: str,
    held_out: str,
    labels: tuple[str, ...],
    assignments: pd.DataFrame | None,
) -> pd.DataFrame:
    names = set(workbook.sheet_names)
    train_sheet = f"{sheet}_train"
    held_out_sheets = [f"{sheet}_{held_out}"]
    if held_out == "validation":
        held_out_sheets.append(f"{sheet}_val")
    matching = [name for name in held_out_sheets if name in names]

    if sheet in names:
        if train_sheet in names or matching:
            raise ValueError(f"{workbook.io}/{sheet}: ambiguous sheet layout.")
        table = load_sheet(workbook, sheet, labels)
    else:
        if train_sheet not in names or len(matching) != 1:
            raise ValueError(f"{workbook.io}/{sheet}: missing feature sheets.")
        parts = []
        for name, partition in ((train_sheet, "train"), (matching[0], held_out)):
            part = load_sheet(workbook, name, labels)
            if "partition" in part and not part["partition"].eq(partition).all():
                raise ValueError(f"{workbook.io}/{name}: incorrect partition.")
            part["partition"] = partition
            parts.append(part)
        table = pd.concat(parts, verify_integrity=True)

    if assignments is not None:
        expected = assignments.set_index("subject_id")
        if set(expected.index) != set(table.index):
            raise ValueError(f"{workbook.io}/{sheet}: IDs differ from nested manifest.")
        expected = expected.loc[table.index]
        if not table["label"].eq(expected["true_label"]).all():
            raise ValueError(f"{workbook.io}/{sheet}: labels differ from nested manifest.")
        if "partition" in table and not table["partition"].eq(expected["partition"]).all():
            raise ValueError(f"{workbook.io}/{sheet}: partitions differ from nested manifest.")
        table["partition"] = expected["partition"]

    if "partition" not in table:
        raise ValueError(
            f"{workbook.io}/{sheet}: specify the partition in column 38, "
            "use separate train/held-out sheets, or supply an existing nested manifest."
        )
    if set(table["partition"]) != {"train", held_out}:
        raise ValueError(f"{workbook.io}/{sheet}: expected train and {held_out} rows.")
    if set(table.loc[table["partition"] == "train", "label"]) != set(labels):
        raise ValueError(f"{workbook.io}/{sheet}: a class is absent from training data.")
    return table


def read_feature_pair(
    source_book: pd.ExcelFile,
    scalp_book: pd.ExcelFile,
    sheet: str,
    held_out: str,
    labels: tuple[str, ...],
    assignments: pd.DataFrame | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    source = load_partitioned_fold(source_book, sheet, held_out, labels, assignments)
    scalp = load_partitioned_fold(scalp_book, sheet, held_out, labels, assignments)
    if set(source.index) != set(scalp.index):
        raise ValueError(f"{sheet}: Source/Scalp subject IDs differ.")
    scalp = scalp.loc[source.index]
    if not source[["label", "partition"]].equals(scalp[["label", "partition"]]):
        raise ValueError(f"{sheet}: Source/Scalp labels or partitions differ.")
    return source, scalp


def task_feature_paths(
    task: str, args: argparse.Namespace
) -> tuple[str, str]:
    if task == "four_class":
        return args.source_data, args.scalp_data
    if task == "three_class":
        return args.three_class_source_data, args.three_class_scalp_data
    raise ValueError(f"Unknown task: {task}")


def validate_task_feature_paths(args: argparse.Namespace) -> None:
    if not {"four_class", "three_class"}.issubset(args.tasks):
        return
    four_paths = [Path(value).resolve() for value in
                  task_feature_paths("four_class", args)]
    three_paths = [Path(value).resolve() for value in
                   task_feature_paths("three_class", args)]
    for four_path in four_paths:
        for three_path in three_paths:
            if four_path == three_path or (
                four_path.exists() and three_path.exists()
                and four_path.samefile(three_path)
            ):
                raise ValueError(
                    "Four-class and three-class tasks must use separate "
                    f"feature workbooks; shared file: {three_path}"
                )


def prepare_task(task: str, args: argparse.Namespace) -> dict:
    labels = TASKS[task]
    source_path, scalp_path = task_feature_paths(task, args)
    manifest_path = (
        args.three_class_fold_manifest
        if task == "three_class" and args.three_class_fold_manifest
        else args.fold_manifest
    )
    manifest = read_manifest(manifest_path, task) if manifest_path else None

    def assignments(repeat: int, fold: int, inner_fold: int):
        if manifest is None:
            return None
        return manifest.loc[
            (manifest["repeat"] == repeat)
            & (manifest["outer_fold"] == fold)
            & (manifest["inner_fold"] == inner_fold)
        ]

    fold_keys = {
        (r, f, i)
        for r in range(1, args.repeats + 1)
        for f in range(1, args.outer_splits + 1)
        for i in range(args.inner_splits + 1)
    }
    if manifest is not None:
        manifest_keys = set(
            manifest[["repeat", "outer_fold", "inner_fold"]]
            .itertuples(index=False, name=None)
        )
        if manifest_keys != fold_keys:
            raise ValueError(f"{task}: manifest fold indices do not match the requested CV.")

    feature_columns = [f"x{i}" for i in range(N_FEATURES)]
    folds = []
    subject_ids = None
    cohort_labels = None
    used_names = set()
    with pd.ExcelFile(source_path) as source_book, pd.ExcelFile(scalp_path) as scalp_book:
        for repeat in range(1, args.repeats + 1):
            tested = set()
            for fold in range(1, args.outer_splits + 1):
                sheet = args.sheet_pattern.format(repeat=repeat, fold=fold, task=task)
                inner_names = [
                    args.inner_sheet_pattern.format(
                        repeat=repeat, fold=fold, inner_fold=i, task=task
                    )
                    for i in range(1, args.inner_splits + 1)
                ]
                for name in [sheet, *inner_names]:
                    if name.casefold() in used_names:
                        raise ValueError(f"Repeated fold sheet name: {name}")
                    used_names.add(name.casefold())

                source, scalp = read_feature_pair(
                    source_book, scalp_book, sheet, "test", labels,
                    assignments(repeat, fold, 0),
                )
                if subject_ids is None:
                    subject_ids = sorted(source.index, key=subject_sort_key)
                    cohort_labels = source.loc[subject_ids, "label"].copy()
                if set(source.index) != set(subject_ids):
                    raise ValueError(f"{task}/{sheet}: cohort IDs differ across outer folds.")
                source = source.loc[subject_ids]
                scalp = scalp.loc[subject_ids]
                if not source["label"].equals(cohort_labels):
                    raise ValueError(f"{task}/{sheet}: inconsistent subject labels.")

                train_index = np.flatnonzero(source["partition"].to_numpy() == "train")
                test_index = np.flatnonzero(source["partition"].to_numpy() == "test")
                outer_train_ids = source.index[train_index].tolist()
                outer_test_ids = set(source.index[test_index])
                if tested & outer_test_ids:
                    raise ValueError(f"{task}/{sheet}: repeated outer test subjects.")
                tested.update(outer_test_ids)

                validated = set()
                inner_folds = []
                for inner_fold, inner_sheet in enumerate(inner_names, 1):
                    inner_source, inner_scalp = read_feature_pair(
                        source_book, scalp_book, inner_sheet, "validation", labels,
                        assignments(repeat, fold, inner_fold),
                    )
                    if set(inner_source.index) != set(outer_train_ids):
                        raise ValueError(
                            f"{task}/{inner_sheet}: inner subjects must match "
                            "the corresponding outer training set."
                        )
                    inner_source = inner_source.loc[outer_train_ids]
                    inner_scalp = inner_scalp.loc[outer_train_ids]
                    if not inner_source["label"].equals(cohort_labels.loc[outer_train_ids]):
                        raise ValueError(f"{task}/{inner_sheet}: inconsistent subject labels.")

                    partition = inner_source["partition"].to_numpy()
                    fit_index = np.flatnonzero(partition == "train")
                    val_index = np.flatnonzero(partition == "validation")
                    val_ids = set(inner_source.index[val_index])
                    if validated & val_ids:
                        raise ValueError(f"{task}/{inner_sheet}: repeated inner validation subjects.")
                    validated.update(val_ids)
                    inner_folds.append({
                        "inner_fold": inner_fold,
                        "sheet": inner_sheet,
                        "fit_index": fit_index,
                        "val_index": val_index,
                        "source_X": inner_source[feature_columns].to_numpy(dtype=float),
                        "scalp_X": inner_scalp[feature_columns].to_numpy(dtype=float),
                    })
                if validated != set(outer_train_ids):
                    raise ValueError(f"{task}/{sheet}: incomplete inner validation coverage.")

                folds.append({
                    "repeat": repeat,
                    "fold": fold,
                    "sheet": sheet,
                    "train_index": train_index,
                    "test_index": test_index,
                    "inner_folds": inner_folds,
                    "source_X": source[feature_columns].to_numpy(dtype=float),
                    "scalp_X": scalp[feature_columns].to_numpy(dtype=float),
                })
            if tested != set(subject_ids):
                raise ValueError(f"{task}/R{repeat}: incomplete outer test coverage.")

    label_to_index = {label: i for i, label in enumerate(labels)}
    y = cohort_labels.map(label_to_index).to_numpy(dtype=int)
    return {
        "task": task,
        "labels": labels,
        "subject_ids": np.asarray(subject_ids),
        "y": y,
        "folds": folds,
    }


def classical_estimator(name: str, seed: int):
    if name == "SVM":
        estimator = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", SVC(probability=True, random_state=seed)),
            ]
        )
        grid = SVM_GRID
    elif name == "KNN":
        estimator = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", KNeighborsClassifier()),
            ]
        )
        grid = KNN_GRID
    elif name == "RF":
        estimator = RandomForestClassifier(random_state=seed, n_jobs=1)
        grid = RF_GRID
    elif name == "LR":
        estimator = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        penalty="l2",
                        solver="lbfgs",
                        max_iter=5000,
                        random_state=seed,
                    ),
                ),
            ]
        )
        grid = LR_GRID
    else:
        raise ValueError(f"Unsupported model: {name}")

    return estimator, grid


def score_classical(
    estimator,
    params: dict,
    inner_folds: list[dict],
    feature_key: str,
    y_train: np.ndarray,
) -> float:
    scores = []
    for inner in inner_folds:
        X = inner[feature_key]
        fit_index = inner["fit_index"]
        val_index = inner["val_index"]
        model = clone(estimator).set_params(**params)
        model.fit(X[fit_index], y_train[fit_index])
        probabilities = model.predict_proba(X[val_index])
        predictions = model.classes_[np.argmax(probabilities, axis=1)]
        scores.append(
            accuracy_score(y_train[val_index], predictions)
        )
    return float(np.mean(scores))


def tune_classical(
    name: str,
    inner_folds: list[dict],
    feature_key: str,
    y_train: np.ndarray,
    seed: int,
    n_jobs: int,
):
    estimator, grid = classical_estimator(name, seed)
    candidates = list(ParameterGrid(grid))
    scores = Parallel(n_jobs=n_jobs)(
        delayed(score_classical)(estimator, params, inner_folds, feature_key, y_train)
        for params in candidates
    )
    best_index = int(np.argmax(scores))
    best_params = candidates[best_index]
    return (
        clone(estimator).set_params(**best_params),
        best_params,
        scores[best_index],
    )


if nn is not None:

    class ResidualBlockV1(nn.Module):
        def __init__(self, dropout: float):
            super().__init__()
            self.block = nn.Sequential(
                nn.Linear(64, 64),
                nn.LayerNorm(64),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(64, 64),
                nn.LayerNorm(64),
                nn.Dropout(dropout),
            )
            self.activation = nn.GELU()

        def forward(self, inputs: torch.Tensor) -> torch.Tensor:
            return self.activation(inputs + self.block(inputs))


    class FeatureResNetV1(nn.Module):
        def __init__(self, n_classes: int, dropout: float):
            super().__init__()
            self.input = nn.Sequential(
                nn.Linear(N_FEATURES, 64),
                nn.LayerNorm(64),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.blocks = nn.Sequential(
                *[ResidualBlockV1(dropout) for _ in range(3)]
            )
            self.output = nn.Linear(64, n_classes)

        def forward(self, inputs: torch.Tensor) -> torch.Tensor:
            return self.output(self.blocks(self.input(inputs)))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def get_device(requested: str) -> "torch.device":
    if torch is None:
        raise ImportError("PyTorch is required for ResNet.")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(requested)


def fit_resnet(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_classes: int,
    config: dict[str, float],
    epochs: int,
    batch_size: int,
    device: "torch.device",
    seed: int,
) -> tuple["FeatureResNetV1", StandardScaler]:
    set_seed(seed)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train).astype(np.float32)
    dataset = TensorDataset(
        torch.tensor(X_scaled),
        torch.tensor(y_train, dtype=torch.long),
    )
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )
    model = FeatureResNetV1(n_classes, config["dropout"]).to(device)
    counts = np.bincount(y_train, minlength=n_classes)
    weights = len(y_train) / (n_classes * np.maximum(counts, 1))
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )
    for _ in range(epochs):
        model.train()
        for batch_X, batch_y in loader:
            optimizer.zero_grad()
            loss = criterion(model(batch_X.to(device)), batch_y.to(device))
            loss.backward()
            optimizer.step()
    return model, scaler


def predict_resnet(
    model: "FeatureResNetV1",
    scaler: StandardScaler,
    X: np.ndarray,
    batch_size: int,
    device: "torch.device",
) -> np.ndarray:
    model.eval()
    dataset = TensorDataset(
        torch.tensor(scaler.transform(X).astype(np.float32))
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    probabilities = []
    with torch.no_grad():
        for (batch_X,) in loader:
            logits = model(batch_X.to(device))
            probabilities.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(probabilities)


def tune_resnet(
    inner_folds: list[dict],
    feature_key: str,
    y_train: np.ndarray,
    n_classes: int,
    args: argparse.Namespace,
    device: "torch.device",
    seed: int,
) -> tuple[dict[str, float], float]:
    keys = tuple(RESNET_GRID)
    best_config = None
    best_score = -1.0
    for values in itertools.product(*(RESNET_GRID[key] for key in keys)):
        config = dict(zip(keys, values))
        scores = []
        for inner_fold, inner in enumerate(inner_folds):
            X = inner[feature_key]
            fit_index = inner["fit_index"]
            val_index = inner["val_index"]
            model, scaler = fit_resnet(
                X[fit_index],
                y_train[fit_index],
                n_classes,
                config,
                args.resnet_epochs,
                args.batch_size,
                device,
                seed + inner_fold,
            )
            probabilities = predict_resnet(
                model, scaler, X[val_index], args.batch_size, device
            )
            scores.append(
                accuracy_score(
                    y_train[val_index], np.argmax(probabilities, axis=1)
                )
            )
        score = float(np.mean(scores))
        if score > best_score:
            best_config = config
            best_score = score
    return best_config, best_score


def evaluate(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    labels: tuple[str, ...],
) -> tuple[dict[str, float], np.ndarray, pd.DataFrame]:
    predictions = np.argmax(probabilities, axis=1)
    indices = np.arange(len(labels))
    matrix = confusion_matrix(y_true, predictions, labels=indices)
    sensitivity = np.divide(
        np.diag(matrix),
        matrix.sum(axis=1),
        out=np.zeros(len(labels), dtype=float),
        where=matrix.sum(axis=1) > 0,
    )
    per_class = pd.DataFrame(
        {
            "class_label": labels,
            "class_name": [CLASS_NAMES[label] for label in labels],
            "sensitivity": sensitivity,
            "precision": precision_score(
                y_true,
                predictions,
                labels=indices,
                average=None,
                zero_division=0,
            ),
        }
    )
    metrics = {
        "accuracy": accuracy_score(y_true, predictions),
        "balanced_accuracy": balanced_accuracy_score(y_true, predictions),
        "macro_f1": f1_score(y_true, predictions, average="macro"),
        "quadratic_weighted_kappa": cohen_kappa_score(
            y_true,
            predictions,
            weights="quadratic",
        ),
    }
    return metrics, matrix, per_class


def run_task(
    prepared: dict,
    args: argparse.Namespace,
    output_root: Path,
) -> None:
    task = prepared["task"]
    labels = prepared["labels"]
    subject_ids = prepared["subject_ids"]
    y = prepared["y"]
    task_dir = output_root / task
    task_dir.mkdir(parents=True, exist_ok=True)
    device = get_device(args.device) if "ResNet" in args.models else None

    metric_rows = []
    class_rows = []
    confusion_rows = []
    fold_rows = []
    parameter_rows = []
    final_rows = []

    for model_name in args.models:
        for representation, feature_key in (
            ("Source", "source_X"),
            ("Scalp", "scalp_X"),
        ):
            probability_sum = np.zeros((len(y), len(labels)))
            probability_count = np.zeros(len(y), dtype=int)

            for fold_data in prepared["folds"]:
                train_index = fold_data["train_index"]
                test_index = fold_data["test_index"]
                X = fold_data[feature_key]
                seed = (
                    args.seed
                    + fold_data["repeat"] * 1000
                    + fold_data["fold"] * 10
                )
                inner_folds = fold_data["inner_folds"]
                y_train = y[train_index]

                if model_name == "ResNet":
                    best_params, inner_score = tune_resnet(
                        inner_folds,
                        feature_key,
                        y_train,
                        len(labels),
                        args,
                        device,
                        seed,
                    )
                    model, scaler = fit_resnet(
                        X[train_index],
                        y[train_index],
                        len(labels),
                        best_params,
                        args.resnet_epochs,
                        args.batch_size,
                        device,
                        seed + 900000,
                    )
                    probabilities = predict_resnet(
                        model,
                        scaler,
                        X[test_index],
                        args.batch_size,
                        device,
                    )
                else:
                    model, best_params, inner_score = tune_classical(
                        model_name,
                        inner_folds,
                        feature_key,
                        y_train,
                        seed,
                        args.n_jobs,
                    )
                    model.fit(X[train_index], y_train)
                    raw_probabilities = model.predict_proba(X[test_index])
                    probabilities = np.zeros((len(test_index), len(labels)))
                    probabilities[:, model.classes_.astype(int)] = raw_probabilities

                probability_sum[test_index] += probabilities
                probability_count[test_index] += 1
                fold_predictions = np.argmax(probabilities, axis=1)
                parameter_rows.append(
                    {
                        "task": task,
                        "model": model_name,
                        "representation": representation,
                        "repeat": fold_data["repeat"],
                        "fold": fold_data["fold"],
                        "sheet": fold_data["sheet"],
                        "inner_accuracy": inner_score,
                        "outer_accuracy": accuracy_score(
                            y[test_index],
                            fold_predictions,
                        ),
                        "parameters": json.dumps(best_params),
                    }
                )
                for position, index in enumerate(test_index):
                    row = {
                        "task": task,
                        "model": model_name,
                        "representation": representation,
                        "repeat": fold_data["repeat"],
                        "fold": fold_data["fold"],
                        "sheet": fold_data["sheet"],
                        "subject_id": subject_ids[index],
                        "true_label": labels[y[index]],
                        "pred_label": labels[fold_predictions[position]],
                    }
                    for class_index, label in enumerate(labels):
                        row[f"probability_{label}"] = probabilities[
                            position, class_index
                        ]
                    fold_rows.append(row)

            if not np.all(probability_count == args.repeats):
                raise RuntimeError("Each subject must be tested once per repeat.")
            mean_probabilities = probability_sum / probability_count[:, None]
            predictions = np.argmax(mean_probabilities, axis=1)
            metrics, matrix, per_class = evaluate(
                y,
                mean_probabilities,
                labels,
            )
            for name, value in metrics.items():
                metric_rows.append(
                    {
                        "task": task,
                        "model": model_name,
                        "representation": representation,
                        "metric": name,
                        "value": value,
                    }
                )
            per_class.insert(0, "representation", representation)
            per_class.insert(0, "model", model_name)
            per_class.insert(0, "task", task)
            class_rows.extend(per_class.to_dict("records"))
            for true_index, true_label in enumerate(labels):
                for pred_index, pred_label in enumerate(labels):
                    confusion_rows.append(
                        {
                            "task": task,
                            "model": model_name,
                            "representation": representation,
                            "true_label": true_label,
                            "predicted_label": pred_label,
                            "count": matrix[true_index, pred_index],
                        }
                    )
            for index, subject_id in enumerate(subject_ids):
                row = {
                    "task": task,
                    "model": model_name,
                    "representation": representation,
                    "subject_id": subject_id,
                    "true_label": labels[y[index]],
                    "pred_label": labels[predictions[index]],
                }
                for class_index, label in enumerate(labels):
                    row[f"mean_probability_{label}"] = mean_probabilities[
                        index, class_index
                    ]
                final_rows.append(row)

    outputs = {
        "metrics.csv": metric_rows,
        "per_class_metrics.csv": class_rows,
        "confusion_matrices.csv": confusion_rows,
        "fold_predictions.csv": fold_rows,
        "fold_parameters.csv": parameter_rows,
        "final_predictions.csv": final_rows,
    }
    for filename, rows in outputs.items():
        pd.DataFrame(rows).to_csv(task_dir / filename, index=False)


def main() -> None:
    args = parse_args()
    if (
        min(args.repeats, args.resnet_epochs, args.batch_size) < 1
        or min(args.outer_splits, args.inner_splits) < 2
        or args.n_jobs == 0
    ):
        raise ValueError("Invalid repeat, split, training, or job counts.")
    set_seed(args.seed)
    if torch is not None and "ResNet" in args.models:
        torch.set_num_threads(1)
    validate_task_feature_paths(args)
    prepared_tasks = []
    for task in args.tasks:
        source_path, scalp_path = task_feature_paths(task, args)
        print(f"[{task}] Source workbook: {source_path}")
        print(f"[{task}] Scalp workbook: {scalp_path}")
        prepared_tasks.append(prepare_task(task, args))

    if args.dry_run:
        print("All predefined outer and inner feature partitions validated.")
        return

    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    for prepared in prepared_tasks:
        run_task(prepared, args, output_root)


if __name__ == "__main__":
    main()
