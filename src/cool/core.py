from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence
import warnings

import numpy as np
import pandas as pd

try:
    from . import _native
except Exception:  # pragma: no cover - exercised when installed without extension
    _native = None


ArrayLike = Sequence[float] | np.ndarray | pd.Series | pd.DataFrame


def _rng(random_state=None) -> np.random.Generator:
    if isinstance(random_state, np.random.Generator):
        return random_state
    return np.random.default_rng(random_state)


def _matrix(x: ArrayLike) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return arr


def _vector(x: ArrayLike, n: int | None = None, default: float = 0.0) -> np.ndarray:
    arr = np.asarray(x, dtype=float).reshape(-1)
    if n is not None and arr.size != n:
        return np.full(n, default, dtype=float)
    return arr


def _resolve_batch_size(batch_size: int | None, n_samples: int) -> int:
    if batch_size is None:
        return n_samples
    batch_size = int(batch_size)
    if batch_size < 1:
        raise ValueError("batch_size must be a positive integer or None for full-batch training")
    return min(batch_size, n_samples)


def _names(x: ArrayLike) -> list[str]:
    if isinstance(x, pd.DataFrame):
        return list(x.columns)
    return [f"X{i + 1}" for i in range(_matrix(x).shape[1])]


def random(r: int, c: int, random_state=None) -> np.ndarray:
    """Gamma initialization used by the original R package."""
    return _rng(random_state).gamma(shape=1.0, scale=1.0 / 100.0, size=(r, c))


def relu(input: ArrayLike) -> np.ndarray:
    arr = np.asarray(input, dtype=float)
    return np.maximum(arr, 0.0)


def relu_neg(input: ArrayLike) -> np.ndarray:
    arr = np.asarray(input, dtype=float)
    return np.minimum(arr, 0.0)


@dataclass
class CoOLModel:
    W1: np.ndarray
    B1: np.ndarray
    W2: np.ndarray
    B2: np.ndarray
    C2: np.ndarray
    train_performance: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    epochs: int | None = None
    best_epoch: int | None = None
    test_performance: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    weight_performance: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    baseline_risk_monitor: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))

    def __post_init__(self) -> None:
        self.W1 = _matrix(self.W1)
        self.B1 = _matrix(self.B1)
        self.W2 = _matrix(self.W2)
        self.B2 = _matrix(self.B2)
        self.C2 = _matrix(self.C2)
        self.train_performance = np.asarray(self.train_performance, dtype=float).reshape(-1)
        self.test_performance = np.asarray(self.test_performance, dtype=float).reshape(-1)
        self.weight_performance = np.asarray(self.weight_performance, dtype=float).reshape(-1)
        self.baseline_risk_monitor = np.asarray(self.baseline_risk_monitor, dtype=float).reshape(-1)

    def __getitem__(self, index: int) -> np.ndarray:
        return [self.W1, self.B1, self.W2, self.B2, self.C2][index]

    def as_dict(self) -> dict[str, np.ndarray | int | None]:
        return {
            "W1": self.W1,
            "B1": self.B1,
            "W2": self.W2,
            "B2": self.B2,
            "C2": self.C2,
            "train_performance": self.train_performance,
            "test_performance": self.test_performance,
            "weight_performance": self.weight_performance,
            "baseline_risk_monitor": self.baseline_risk_monitor,
            "epochs": self.epochs,
            "best_epoch": self.best_epoch,
        }


def _as_model(model: CoOLModel | dict | Sequence[np.ndarray]) -> CoOLModel:
    if isinstance(model, CoOLModel):
        return model
    if isinstance(model, dict):
        return CoOLModel(
            model["W1"],
            model["B1"],
            model["W2"],
            model["B2"],
            model.get("C2", np.array([[0.0]])),
            model.get("train_performance", []),
            model.get("epochs"),
            model.get("best_epoch"),
            model.get("test_performance", []),
            model.get("weight_performance", []),
            model.get("baseline_risk_monitor", []),
        )
    return CoOLModel(model[0], model[1], model[2], model[3], model[4])


def _draw_binary(rng: np.random.Generator, n: int, p_one: float) -> np.ndarray:
    return rng.choice([1.0, 0.0], size=n, p=[p_one, 1.0 - p_one])


class _NoOpProgressBar:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False

    def update(self, n: int) -> None:
        del n

    def set_postfix(self, *args, **kwargs) -> None:
        del args, kwargs


def _progress_bar(total: int, desc: str, enabled: bool):
    if not enabled:
        return _NoOpProgressBar()
    try:
        from tqdm.auto import tqdm
    except Exception:
        return _NoOpProgressBar()
    return tqdm(total=total, desc=desc, unit="epoch", leave=True)


def working_example(n: int, random_state=None) -> pd.DataFrame:
    rng = _rng(random_state)
    drug_a = _draw_binary(rng, n, 0.2)
    sex = _draw_binary(rng, n, 0.5)
    drug_b = _draw_binary(rng, n, 0.2)
    y = _draw_binary(rng, n, 0.05)
    mask = (sex == 0) & (drug_a == 1) & (rng.random(n) < 0.15)
    y[mask] = 1
    mask = (sex == 1) & (drug_b == 1) & (rng.random(n) < 0.15)
    y[mask] = 1
    return pd.DataFrame({"Y": y, "sex": sex, "drug_a": drug_a, "drug_b": drug_b})


def binary_encode_exposure_data(exposure_data: ArrayLike) -> pd.DataFrame:
    df = pd.DataFrame(exposure_data).copy()
    for col in df.columns:
        df[col] = df[col].astype("category")
    return pd.get_dummies(df, dtype=float)


def initiate_neural_network(
    inputs: int,
    output: ArrayLike,
    hidden: int = 10,
    random_state=None,
) -> CoOLModel:
    rng = _rng(random_state)
    return CoOLModel(
        W1=np.abs(random(inputs, hidden, rng)),
        B1=-np.abs(random(1, hidden, rng)),
        W2=np.ones((hidden, 1), dtype=float),
        B2=np.array([[float(np.mean(output))]], dtype=float),
        C2=np.abs(random(1, 1, rng)),
        train_performance=np.array([], dtype=float),
        epochs=None,
        best_epoch=None,
    )


def cpp_train_network_relu(
    x: ArrayLike,
    y: ArrayLike,
    c: ArrayLike,
    testx: ArrayLike,
    testy: ArrayLike,
    testc: ArrayLike,
    W1_input: ArrayLike,
    B1_input: ArrayLike,
    W2_input: ArrayLike,
    B2_input: ArrayLike,
    C2_input: ArrayLike,
    ipw: ArrayLike,
    lr: float = 0.01,
    maxepochs: int = 100,
    input_parameter_reg: float = 0.000001,
    drop_out: int = 0,
    fix_baseline_risk: float = -1,
    batch_size: int | None = 1,
    verbose: bool = True,
    *,
    random_state=None,
    use_native: bool = True,
) -> CoOLModel:
    resolved_batch_size = _resolve_batch_size(batch_size, _vector(y).size)
    if use_native and _native is not None and random_state is None and resolved_batch_size == 1:
        result = _native.cpp_train_network_relu(
            _matrix(x),
            _vector(y),
            _vector(c),
            _matrix(testx),
            _vector(testy),
            _vector(testc),
            _matrix(W1_input),
            _matrix(B1_input),
            _matrix(W2_input),
            _matrix(B2_input),
            _matrix(C2_input),
            _vector(ipw),
            float(lr),
            int(maxepochs),
            float(input_parameter_reg),
            int(drop_out),
            float(fix_baseline_risk),
        )
        return CoOLModel(**result)

    return _python_train_network_relu(
        x,
        y,
        c,
        testx,
        testy,
        testc,
        W1_input,
        B1_input,
        W2_input,
        B2_input,
        C2_input,
        ipw,
        lr=lr,
        maxepochs=maxepochs,
        input_parameter_reg=input_parameter_reg,
        drop_out=drop_out,
        fix_baseline_risk=fix_baseline_risk,
        batch_size=resolved_batch_size,
        verbose=verbose,
        random_state=random_state,
    )


def _python_train_network_relu(
    x: ArrayLike,
    y: ArrayLike,
    c: ArrayLike,
    testx: ArrayLike,
    testy: ArrayLike,
    testc: ArrayLike,
    W1_input: ArrayLike,
    B1_input: ArrayLike,
    W2_input: ArrayLike,
    B2_input: ArrayLike,
    C2_input: ArrayLike,
    ipw: ArrayLike,
    lr: float = 0.01,
    maxepochs: int = 100,
    input_parameter_reg: float = 0.000001,
    drop_out: int = 0,
    fix_baseline_risk: float = -1,
    batch_size: int | None = 1,
    verbose: bool = True,
    random_state=None,
) -> CoOLModel:
    x = _matrix(x)
    y = _vector(y)
    c = _vector(c, x.shape[0], default=0.0)
    testx = _matrix(testx)
    testy = _vector(testy)
    testc = _vector(testc, testx.shape[0], default=0.0)
    ipw = _vector(ipw, x.shape[0], default=1.0)
    W1 = _matrix(W1_input).copy()
    B1 = _matrix(B1_input).copy()
    W2 = _matrix(W2_input).copy()
    B2 = _matrix(B2_input).copy()
    C2 = _matrix(C2_input).copy()
    if fix_baseline_risk >= 0:
        B2[...] = fix_baseline_risk

    nsamples = y.size
    mean_y = float(np.mean(y))
    W1_previous_step = W1.copy()
    trainperf = np.empty(int(maxepochs), dtype=float)
    testperf = np.empty(int(maxepochs), dtype=float)
    trainweights = np.empty(int(maxepochs), dtype=float)
    baseline_risks = np.empty(int(maxepochs), dtype=float)
    rng = _rng(random_state)
    sparse_data = False
    resolved_batch_size = _resolve_batch_size(batch_size, nsamples)

    for epoch in range(int(maxepochs)):
        shuffled = rng.permutation(nsamples)
        for start in range(0, nsamples, resolved_batch_size):
            rows = shuffled[start : start + resolved_batch_size]
            if resolved_batch_size == 1:
                row = int(rows[0])
                h = relu(x[row : row + 1, :] @ W1 + B1)
                o = float(relu(h @ W2 + B2 + c[row] * C2)[0, 0])
                E_outO = -(y[row] - o)
                netO_outH = W2.T
                if drop_out == 0:
                    gate = netO_outH * (h > 0)
                    for g in range(W1.shape[0]):
                        W1[g : g + 1, :] = relu(
                            W1[g : g + 1, :]
                            - ipw[row] * lr * E_outO * gate * x[row, g]
                            - ipw[row] * lr * input_parameter_reg
                        )
                else:
                    gate = (W1 > 0) * netO_outH * (h > 0)
                    for g in range(W1.shape[0]):
                        W1[g : g + 1, :] = relu(
                            W1[g : g + 1, :]
                            - ipw[row] * lr * E_outO * gate[g : g + 1, :] * x[row, g]
                            - ipw[row] * lr * input_parameter_reg
                        )

                B1 = relu_neg(B1 - ipw[row] * lr * E_outO * (netO_outH * (h > 0)))
                if fix_baseline_risk < 0:
                    B2 = relu(B2 - ipw[row] * lr / 10.0 * E_outO)
                    C2 = relu(C2[0, 0] - ipw[row] * lr / 10.0 * E_outO * c[row]).reshape(1, 1)
                continue

            x_batch = x[rows, :]
            y_batch = y[rows]
            c_batch = c[rows]
            ipw_batch = ipw[rows]
            h = relu(x_batch @ W1 + B1)
            o = relu(h @ W2 + B2 + c_batch.reshape(-1, 1) * C2).reshape(-1)
            weighted_error = ipw_batch * (-(y_batch - o))
            hidden_gate = (h > 0) * W2.T
            gradient_signal = weighted_error.reshape(-1, 1) * hidden_gate
            grad_W1 = x_batch.T @ gradient_signal / rows.size
            if drop_out == 1:
                grad_W1 = grad_W1 * (W1 > 0)
            grad_B1 = np.mean(gradient_signal, axis=0, keepdims=True)
            reg = input_parameter_reg * float(np.mean(ipw_batch))

            W1 = relu(W1 - lr * (grad_W1 + reg))
            B1 = relu_neg(B1 - lr * grad_B1)
            if fix_baseline_risk < 0:
                B2 = relu(B2 - lr / 10.0 * np.mean(weighted_error))
                C2 = relu(C2 - lr / 10.0 * np.mean(weighted_error * c_batch))

        pred_train = relu(relu(x @ W1 + B1) @ W2 + B2[0, 0] + C2[0, 0] * c.reshape(-1, 1))
        pred_test = relu(relu(testx @ W1 + B1) @ W2 + B2[0, 0] + C2[0, 0] * testc.reshape(-1, 1))
        trainperf[epoch] = 0.5 * np.sum((y - pred_train.reshape(-1)) ** 2) / nsamples
        testperf[epoch] = 0.5 * np.sum((testy - pred_test.reshape(-1)) ** 2) / nsamples
        trainweights[epoch] = np.mean((W1 - W1_previous_step) ** 2)
        W1_previous_step = W1.copy()
        baseline_risks[epoch] = B2[0, 0]
        sparse_data = sparse_data or B2[0, 0] == 0

        if verbose and epoch % 10 == 0:
            print(
                f"{epoch} epochs: Train performance of {trainperf[epoch]:f}. "
                f"Baseline risk estimated to {B2[0, 0]:f}."
            )
            if B2[0, 0] > mean_y:
                warnings.warn(
                    "The baseline risk is higher than mean(Y). Consider reducing "
                    "the regularisation of the input parameters.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            if sparse_data:
                warnings.warn(
                    "The baseline risk has at one time been estimated to zero. "
                    "Data may be too sparse.",
                    RuntimeWarning,
                    stacklevel=2,
                )

    return CoOLModel(
        W1=W1,
        B1=B1,
        W2=W2,
        B2=B2,
        C2=C2,
        train_performance=trainperf,
        test_performance=testperf,
        weight_performance=trainweights,
        baseline_risk_monitor=baseline_risks,
        epochs=int(maxepochs),
    )


def train_neural_network(
    X_train: ArrayLike,
    Y_train: ArrayLike,
    X_test: ArrayLike,
    Y_test: ArrayLike,
    model: CoOLModel | dict | Sequence[np.ndarray],
    C_train: ArrayLike = 0,
    C_test: ArrayLike = 0,
    lr: float | Iterable[float] = (1e-4, 1e-5, 1e-6),
    epochs: int = 2000,
    patience: int = 100,
    monitor: bool = True,
    plot_and_evaluation_frequency: int = 50,
    input_parameter_reg: float = 1e-3,
    spline_df: int = 10,
    restore_par_options: bool = True,
    drop_out: int = 0,
    fix_baseline_risk: float = -1,
    ipw: ArrayLike = 1,
    *,
    batch_size: int | None = 32,
    progress_bar: bool = True,
    random_state=None,
    use_native: bool = True,
) -> CoOLModel:
    del restore_par_options
    m = _as_model(model)
    x_train = _matrix(X_train)
    y_train = _vector(Y_train)
    x_test = _matrix(X_test)
    y_test = _vector(Y_test)

    if x_train.shape == x_test.shape and not np.allclose(x_train, x_test):
        print("Training data and test data are not equivalent.")
    if y_train.shape == y_test.shape and not np.allclose(y_train, y_test):
        print("Training outcomes and test outcomes are not equivalent.")

    c_train = _vector(C_train)
    c_test = _vector(C_test)
    if c_train.size != x_train.shape[0]:
        c_train = np.zeros(x_train.shape[0], dtype=float)
        c_test = np.zeros(x_test.shape[0], dtype=float)
        print("Not adjusting for calendar time")
        m.C2 = np.array([[0.0]])
    weights = _vector(ipw)
    if weights.size != x_train.shape[0]:
        weights = np.ones(x_train.shape[0], dtype=float)
        print("Equal weights are applied (assuming no selection bias)")

    lrs = [float(lr)] if np.isscalar(lr) else [float(v) for v in lr]
    rng = _rng(random_state)
    resolved_batch_size = _resolve_batch_size(batch_size, x_train.shape[0])
    for lr_set in lrs:
        print(f"############################## Learning rate: {lr_set} ##############################")
        performance = list(m.train_performance)
        performance_test = list(m.test_performance)
        weight_performance = list(m.weight_performance)
        baseline_risk_monitor = list(m.baseline_risk_monitor)

        completed_epochs = 0
        with _progress_bar(epochs, f"CoOL lr={lr_set:g}", progress_bar) as bar:
            while completed_epochs < epochs:
                chunk_epochs = min(plot_and_evaluation_frequency, epochs - completed_epochs)
                m = cpp_train_network_relu(
                    x_train,
                    y_train,
                    c_train,
                    x_test,
                    y_test,
                    c_test,
                    m.W1,
                    m.B1,
                    m.W2,
                    m.B2,
                    m.C2,
                    weights,
                    lr=lr_set,
                    maxepochs=chunk_epochs,
                    input_parameter_reg=input_parameter_reg,
                    drop_out=drop_out,
                    fix_baseline_risk=fix_baseline_risk,
                    batch_size=resolved_batch_size,
                    verbose=not progress_bar,
                    random_state=rng if (not use_native or resolved_batch_size != 1) else None,
                    use_native=use_native,
                )
                completed_epochs += int(m.train_performance.size)
                performance.extend(m.train_performance)
                performance_test.extend(m.test_performance)
                weight_performance.extend(m.weight_performance)
                baseline_risk_monitor.extend(m.baseline_risk_monitor)
                if m.train_performance.size:
                    bar.update(int(m.train_performance.size))
                    bar.set_postfix(train_mse=f"{m.train_performance[-1]:.4g}", baseline=f"{m.B2[0, 0]:.4g}")
                if len(performance) - int(np.argmin(performance)) - 1 > patience:
                    break
                if monitor:
                    _plot_training_monitor(performance, weight_performance, baseline_risk_monitor, y_train)

        m.train_performance = np.asarray(performance, dtype=float)
        m.test_performance = np.asarray(performance_test, dtype=float)
        m.weight_performance = np.asarray(weight_performance, dtype=float)
        m.baseline_risk_monitor = np.asarray(baseline_risk_monitor, dtype=float)
        m.epochs = epochs
    return m


def _plot_training_monitor(performance, weight_performance, baseline_risk_monitor, y_train) -> None:
    import matplotlib.pyplot as plt

    plt.figure("CoOL training", figsize=(12, 4))
    plt.clf()
    ax = plt.subplot(1, 3, 1)
    ax.plot(performance)
    ax.set(xlabel="Epochs", ylabel="Mean squared error", title="Performance on training data")
    ax = plt.subplot(1, 3, 2)
    values = np.asarray(weight_performance, dtype=float)
    values = values[np.isfinite(values) & (values > 0)]
    ax.plot(np.log(values) if values.size else [])
    ax.set(xlabel="Epochs", ylabel="log mean squared weight difference")
    ax = plt.subplot(1, 3, 3)
    ax.plot(baseline_risk_monitor)
    ax.axhline(float(np.mean(y_train)), linestyle="--")
    ax.set(title="Estimated baseline risk by epoch")
    plt.pause(0.001)


def predict_risks(X: ArrayLike, model: CoOLModel | dict | Sequence[np.ndarray]) -> np.ndarray:
    m = _as_model(model)
    X_arr = _matrix(X)
    H = relu(X_arr @ m.W1 + m.B1)
    o = relu((H @ m.W2).reshape(-1) + m.B2[0, 0])
    if np.max(o) > 1:
        print("Warning: Some predicted risks are above 1")
    return o


def auc(outcome_data: ArrayLike, exposure_data: ArrayLike, model: CoOLModel, title="Receiver operating characteristic curve"):
    y = _vector(outcome_data)
    pred = predict_risks(exposure_data, model)
    try:
        from sklearn.metrics import RocCurveDisplay, roc_auc_score

        import matplotlib.pyplot as plt

        RocCurveDisplay.from_predictions(y, pred)
        plt.title(title)
        return float(roc_auc_score(y, pred))
    except Exception:
        fpr, tpr, value = _roc_curve_auc(y, pred)
        import matplotlib.pyplot as plt

        plt.plot(fpr, tpr, label=f"AUC = {value:.3f}")
        plt.plot([0, 1], [0, 1], linestyle="--", color="0.6")
        plt.title(title)
        plt.legend()
        return value


def _roc_curve_auc(y_true: np.ndarray, score: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    order = np.argsort(-score)
    y = y_true[order]
    positives = np.sum(y == 1)
    negatives = np.sum(y == 0)
    tps = np.cumsum(y == 1)
    fps = np.cumsum(y == 0)
    tpr = np.r_[0, tps / positives if positives else tps]
    fpr = np.r_[0, fps / negatives if negatives else fps]
    return fpr, tpr, float(np.trapz(tpr, fpr))


def layerwise_relevance_propagation(
    X: ArrayLike,
    model: CoOLModel | dict | Sequence[np.ndarray],
) -> pd.DataFrame:
    labels = _names(X)
    X_arr = _matrix(X)
    m = _as_model(model)
    R_X = np.zeros_like(X_arr, dtype=float)
    H_all = relu(X_arr @ m.W1 + m.B1)
    o_all = relu((H_all @ m.W2).reshape(-1) + m.B2[0, 0])

    for i in range(X_arr.shape[0]):
        if i > 0 and i % 1000 == 0:
            print(i)
        H = H_all[i, :]
        o = float(o_all[i])
        pos1 = np.maximum(m.W2[:, 0], 0.0)
        pos1_sum = np.sum(H * pos1)
        if not np.isfinite(pos1_sum) or pos1_sum == 0:
            pos1_sum = 1.0
        pos1 = (H * pos1) / pos1_sum
        if np.any(m.W2 < 0):
            print("Some weights are below 0")
        o = float(relu(o - relu(relu(m.B2))[0, 0]))
        R_H = pos1 * o
        pos2 = np.maximum(m.W1, 0.0)
        if np.any(m.W1 < 0):
            print("Some weights are below 0")
        for g in range(H.size):
            pos2_sum = np.sum(X_arr[i, :] * pos2[:, g])
            if not np.isfinite(pos2_sum) or pos2_sum == 0:
                pos2_sum = 1.0
            R_X[i, :] += (X_arr[i, :] * pos2[:, g]) / pos2_sum * R_H[g]
        if np.sum(R_X[i, :]) == 0 or not np.isfinite(np.sum(R_X[i, :])):
            R_X[i, :] = 0

    out = pd.DataFrame(R_X, columns=labels)
    out["Baseline_risk"] = m.B2[0, 0]
    if np.max(o_all - out.sum(axis=1).to_numpy()) > 1e-6:
        print("WARNING: Some risk contributions do not sum to the predicted value")
    return out


def _weighted_unique_rows(frame: pd.DataFrame, ipw: ArrayLike) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    df = pd.DataFrame(frame).reset_index(drop=True)
    weights = _vector(ipw, len(df), default=1.0)
    grouped = df.assign(_ipw=weights).groupby(list(df.columns), dropna=False, sort=False)["_ipw"].sum()
    unique = grouped.reset_index().drop(columns="_ipw")
    pfreq = grouped.to_numpy(dtype=float)
    keys = pd.MultiIndex.from_frame(unique)
    row_keys = pd.MultiIndex.from_frame(df)
    inverse = keys.get_indexer(row_keys)
    return unique, pfreq, inverse


def _cluster_unique_rows(risk_contributions: ArrayLike, number_of_subgroups: int, ipw: ArrayLike = 1):
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import pdist

    frame = pd.DataFrame(risk_contributions)
    p, pfreq, inverse = _weighted_unique_rows(frame, ipw)
    if len(p) <= 1:
        labels = np.ones(len(frame), dtype=int)
        return labels, None, p, pfreq
    distances = pdist(p.to_numpy(dtype=float), metric="cityblock")
    tree = linkage(distances, method="average")
    unique_clusters = fcluster(tree, t=number_of_subgroups, criterion="maxclust")
    return unique_clusters[inverse], tree, p, pfreq


def number_of_sub_groups(
    risk_contributions: ArrayLike,
    low_number: int = 1,
    high_number: int = 5,
    ipw: ArrayLike = 1,
):
    from scipy.spatial.distance import pdist, squareform

    frame = pd.DataFrame(risk_contributions)
    mean_dist = np.full(high_number + 1, np.nan)
    for k in range(low_number, high_number + 1):
        clusters, _, _, _ = _cluster_unique_rows(frame, k, ipw)
        values = []
        weights = []
        for group in range(1, k + 1):
            subset = frame.loc[clusters == group].to_numpy(dtype=float)
            if len(subset) <= 1:
                values.append(0.0)
            else:
                values.append(float(np.mean(squareform(pdist(subset, metric="cityblock")))))
            weights.append(len(subset))
        mean_dist[k] = float(np.average(values, weights=weights))
        print(f"{k} groups")

    import matplotlib.pyplot as plt

    plt.plot(np.arange(mean_dist.size), mean_dist, marker="o")
    plt.xlabel("Sub-groups")
    plt.ylabel("Mean difference in risk contributions")
    return mean_dist


def dendrogram(risk_contributions: ArrayLike, number_of_subgroups: int = 3, title: str = "Dendrogram", colours=None, ipw: ArrayLike = 1):
    from scipy.cluster.hierarchy import dendrogram as scipy_dendrogram

    clusters, tree, _, _ = _cluster_unique_rows(risk_contributions, number_of_subgroups, ipw)
    import matplotlib.pyplot as plt

    if tree is None:
        plt.title(title)
        return clusters
    scipy_dendrogram(tree, color_threshold=None)
    plt.title(title)
    return clusters


def sub_groups(risk_contributions: ArrayLike, number_of_subgroups: int = 3, ipw: ArrayLike = 1) -> np.ndarray:
    frame = pd.DataFrame(risk_contributions)
    clusters, _, _, _ = _cluster_unique_rows(frame, number_of_subgroups, ipw)
    clus_pred = []
    for group in range(1, number_of_subgroups + 1):
        clus_pred.append(float(frame.loc[clusters == group].mean().sum()))
    order = np.argsort(clus_pred)
    remap = {int(original + 1): int(new + 1) for new, original in enumerate(order)}
    return np.array([remap[int(cluster)] for cluster in clusters], dtype=int)


def calibration_plot(exposure_data: ArrayLike, outcome_data: ArrayLike, model: CoOLModel, sub_groups: ArrayLike, ipw: ArrayLike = 1):
    y = _vector(outcome_data)
    groups = _vector(sub_groups).astype(int)
    weights = _vector(ipw, len(y), default=1.0)
    preds = predict_risks(exposure_data, model)
    c_pred = []
    c_risk = []
    for group in range(1, int(groups.max()) + 1):
        mask = groups == group
        c_pred.append(float(np.mean(preds[mask])))
        c_risk.append(float(np.sum(y[mask] * weights[mask]) / np.sum(weights[mask])))
    import matplotlib.pyplot as plt

    plt.scatter(c_pred, c_risk)
    for i, (x, yy) in enumerate(zip(c_pred, c_risk), start=1):
        plt.text(x, yy, str(i))
    plt.plot([0, 1], [0, 1])
    plt.xlabel("Predicted risk in each sub-group")
    plt.ylabel("Actual risk in each sub-group")
    return np.asarray(c_pred), np.asarray(c_risk)


def prevalence_and_mean_risk_plot(risk_contributions: ArrayLike, sub_groups: ArrayLike, title="Prevalence and mean risk of sub-groups", y_max=None, colours=None, ipw: ArrayLike = 1):
    frame = pd.DataFrame(risk_contributions)
    groups = _vector(sub_groups).astype(int)
    weights = _vector(ipw, len(groups), default=1.0)
    import matplotlib.pyplot as plt

    prev0 = 0.0
    risk_max = max(float(frame.loc[groups == g].mean().sum()) for g in range(1, groups.max() + 1))
    ax = plt.gca()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, y_max if y_max is not None else risk_max * 1.1)
    ax.set_xlabel("Prevalence")
    ax.set_ylabel("Risk")
    ax.set_title(title)
    for group in range(1, int(groups.max()) + 1):
        prev = float(np.sum(weights[groups == group]) / np.sum(weights))
        risk = float(frame.loc[groups == group].mean().sum())
        ax.add_patch(plt.Rectangle((prev0, 0), prev, risk, alpha=0.6))
        prev0 += prev
    ax.axhline(float(frame["Baseline_risk"].mean()), linestyle="--")
    return ax


def sum_of_individual_effects(X: ArrayLike, model: CoOLModel | dict | Sequence[np.ndarray]) -> np.ndarray:
    X_arr = _matrix(X)
    m = _as_model(model)
    effects = np.full(X_arr.shape[0], m.B2[0, 0], dtype=float)
    for i in range(X_arr.shape[1]):
        temp = np.zeros_like(X_arr)
        temp[:, i] = X_arr[:, i]
        effects += np.sum(relu(temp @ m.W1 + m.B1), axis=1)
    return effects


def individual_effects_matrix(X: ArrayLike, model: CoOLModel | dict | Sequence[np.ndarray]) -> pd.DataFrame:
    X_arr = _matrix(X)
    names = _names(X)
    m = _as_model(model)
    out = np.zeros((X_arr.shape[0], X_arr.shape[1] + 1), dtype=float)
    for i in range(X_arr.shape[1]):
        temp = np.zeros_like(X_arr)
        temp[:, i] = X_arr[:, i]
        out[:, i] = np.sum(relu(temp @ m.W1 + m.B1), axis=1)
    out[:, -1] = m.B2[0, 0]
    return pd.DataFrame(out, columns=[*names, "Baseline_risk"])


def mean_risk_contributions_by_sub_group(
    risk_contributions: ArrayLike,
    sub_groups: ArrayLike,
    exposure_data: ArrayLike,
    outcome_data: ArrayLike,
    model: CoOLModel,
    exclude_below: float = 0.001,
    colours=None,
    ipw: ArrayLike = 1,
) -> pd.DataFrame:
    del exposure_data, outcome_data, model, colours, ipw
    frame = pd.DataFrame(risk_contributions)
    groups = _vector(sub_groups).astype(int)
    rows = {}
    for group in range(1, int(groups.max()) + 1):
        rows[f"Group {group}"] = frame.loc[groups == group].mean()
    result = pd.DataFrame(rows)
    visible = result.mask(result < exclude_below, 0.0)
    return visible


def visualised_mean_risk_contributions(results: ArrayLike, sub_groups: ArrayLike, ipw: ArrayLike = 1):
    del sub_groups, ipw
    import matplotlib.pyplot as plt

    frame = pd.DataFrame(results)
    data = frame.iloc[:-1, :] if len(frame) > 1 else frame
    plt.imshow(data.to_numpy(dtype=float), aspect="auto", cmap="hot_r")
    plt.yticks(range(len(data.index)), data.index)
    plt.xticks(range(len(data.columns)), data.columns, rotation=90)
    plt.colorbar()
    return plt.gca()


def visualised_mean_risk_contributions_legend(results: ArrayLike):
    import matplotlib.pyplot as plt

    values = pd.DataFrame(results).to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(1, 4))
    gradient = np.linspace(0, np.nanmax(values), 100).reshape(-1, 1)
    ax.imshow(gradient, aspect="auto", cmap="hot_r", origin="lower")
    ax.set_ylabel("Average risk contributions")
    ax.set_xticks([])
    return ax


def plot_neural_network(model: CoOLModel | dict | Sequence[np.ndarray], names: Sequence[str], arrow_size=None, title="Model connection weights and intercepts"):
    m = _as_model(model)
    import matplotlib.pyplot as plt

    if arrow_size is None:
        arrow_size = 5 / np.max(m.W1)
    fig, ax = plt.subplots()
    ax.set_xlim(0, 4)
    ax.set_ylim(-max(m.W1.shape[0], m.W1.shape[1]) - 1, 0)
    ax.axis("off")
    ax.set_title(title)
    for g in range(m.W2.shape[0]):
        ax.plot([2, 3], [-(g + 1), -(m.W1.shape[1] + 1) / 2], color="lightgrey", linewidth=abs(m.W2[g, 0]) * 5)
    for g in range(m.W1.shape[0]):
        for h in range(m.W1.shape[1]):
            alpha = 1 if m.W1[g, h] > 0 else 0
            ax.plot([1, 2], [-(g + 1), -(h + 1)], color=(0.12, 0.47, 0.71, alpha), linewidth=abs(m.W1[g, h]) * arrow_size)
    for i, label in enumerate(names):
        ax.text(1, -(i + 1), label, ha="right", va="center")
    for h in range(m.W1.shape[1]):
        ax.text(2, -(h + 1), f"a={m.B1[0, h]:.2f}", ha="center", va="bottom")
    ax.text(3, -(m.W1.shape[1] + 1) / 2, f"R^b+={m.B2[0, 0]:.2f}", ha="center", va="top")
    return ax


def common_simulation(n: int, random_state=None) -> pd.DataFrame:
    rng = _rng(random_state)
    A, B, C, D, E, F, U = [_draw_binary(rng, n, 0.3) for _ in range(7)]
    Y = _draw_binary(rng, n, 0.01)
    B[(U == 1) & (rng.random(n) < 0.4)] = 1
    E[(U == 1) & (rng.random(n) < 0.3)] = 1
    Y[(B == 1) & (rng.random(n) < 0.04)] = 1
    Y[(E == 1) & (rng.random(n) < 0.06)] = 1
    return pd.DataFrame({"Y": Y, "A": A, "B": B, "C": C, "D": D, "E": E, "F": F})


def mediation_simulation(n: int, random_state=None) -> pd.DataFrame:
    rng = _rng(random_state)
    A, B, C, D, E, F = [_draw_binary(rng, n, 0.3) for _ in range(6)]
    Y = _draw_binary(rng, n, 0.01)
    E[(B == 1) & (rng.random(n) < 0.2)] = 1
    Y[(B == 1) & (rng.random(n) < 0.04)] = 1
    Y[(E == 1) & (rng.random(n) < 0.06)] = 1
    return pd.DataFrame({"Y": Y, "A": A, "B": B, "C": C, "D": D, "E": E, "F": F})


def confounding_simulation(n: int, random_state=None) -> pd.DataFrame:
    rng = _rng(random_state)
    A, B, D, E, F, C = [_draw_binary(rng, n, 0.3) for _ in range(6)]
    Y = _draw_binary(rng, n, 0.01)
    B[(C == 1) & (rng.random(n) < 0.4)] = 1
    F[(C == 1) & (rng.random(n) < 0.3)] = 1
    Y[(C == 1) & (rng.random(n) < 0.15)] = 1
    return pd.DataFrame({"Y": Y, "A": A, "B": B, "C": C, "D": D, "E": E, "F": F})


def complex_simulation(n: int, random_state=None) -> pd.DataFrame:
    rng = _rng(random_state)
    genes = _draw_binary(rng, n, 0.05)
    living_area = _draw_binary(rng, n, 0.2)
    low_ses = _draw_binary(rng, n, 0.2)
    physically_active = _draw_binary(rng, n, 0.8)
    physically_active[(low_ses == 1) & (rng.random(n) < 0.2)] = 0
    mutation_x = np.zeros(n)
    mutation_x[(genes == 1) & (rng.random(n) < 0.95)] = 1
    ldl = _draw_binary(rng, n, 0.3)
    ldl[(genes == 1) & (rng.random(n) < 0.15)] = 1
    night_shifts = _draw_binary(rng, n, 0.2)
    night_shifts[(living_area == 1) & (rng.random(n) < 0.1)] = 1
    night_shifts[(low_ses == 1) & (rng.random(n) < 0.1)] = 1
    air_pollution = _draw_binary(rng, n, 0.2)
    air_pollution[(living_area == 1) & (rng.random(n) < 0.3)] = 1
    Y = _draw_binary(rng, n, 0.05)
    Y[(physically_active == 0) & (ldl == 1) & (night_shifts == 1) & (rng.random(n) < 0.15)] = 1
    Y[(mutation_x == 1) & (air_pollution == 1) & (rng.random(n) < 0.1)] = 1
    return pd.DataFrame(
        {
            "Y": Y,
            "Physically_active": physically_active,
            "Low_SES": low_ses,
            "Mutation_X": mutation_x,
            "LDL": ldl,
            "Night_shifts": night_shifts,
            "Air_pollution": air_pollution,
        }
    )
