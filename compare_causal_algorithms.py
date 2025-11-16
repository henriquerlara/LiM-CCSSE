import numpy as np
from sklearn.metrics import precision_recall_fscore_support
import lingam
import os
import re
from lingam.utils import make_dot
from typing import Optional

from dataset_generation import (
    generate_categorical_data,
    generate_mixed_data,
    generate_numeric_data,
)

SEED = 3
THRESHOLD = 0.10
LAMBDA1 = 0
ONLY_GLOBAL = False
GENERATE_GRAPHS = False

N_NUM = 5000
N_CAT = 5000
N_MIX = 5000


def _ensure_graphviz_on_path(custom_bin: Optional[str] = None):
    # Em alguns ambientes (venv), o PATH não traz o Graphviz.
    # Detecta o caminho padrão do Windows e injeta no PATH do processo.
    candidates = []
    if custom_bin:
        candidates.append(custom_bin)
    candidates.append(r"C:\Program Files\Graphviz\bin")
    candidates.append(r"C:\Program Files (x86)\Graphviz\bin")
    cur_path = os.environ.get("PATH", "")
    for c in candidates:
        if os.path.isdir(c) and c not in cur_path:
            os.environ["PATH"] = f"{c};{cur_path}"
            dot_path = os.path.join(c, "dot.exe")
            if os.path.isfile(dot_path):
                os.environ.setdefault("GRAPHVIZ_DOT", dot_path)
            break


def save_graph(B, title, filepath):
    # usa graphviz via make_dot
    _ensure_graphviz_on_path()
    dot = make_dot(B)
    # garante diretório e salva como .png no caminho pedido
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    base, _ = os.path.splitext(filepath)
    dot.render(base, format="png", cleanup=True)


def compute_prf1(true_B, pred_B):
    T = (np.abs(true_B) > 0).astype(int)
    P = (np.abs(pred_B) > 0).astype(int)
    # remove diagonal: auto-loops não contam
    mask = ~np.eye(T.shape[0], dtype=bool)
    y_true = T[mask].ravel()
    y_pred = P[mask].ravel()
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    return precision, recall, f1


def compute_shd(true_B, pred_B):
    # Structural Hamming Distance: número de operações para transformar pred em true
    d = true_B.shape[0]
    T_dir = (np.abs(true_B) > 0).astype(int)
    P_dir = (np.abs(pred_B) > 0).astype(int)

    # esqueletos: ignoram direção das arestas
    T_skel = ((T_dir + T_dir.T) > 0).astype(int)
    P_skel = ((P_dir + P_dir.T) > 0).astype(int)

    # arestas adicionadas e removidas (comparando esqueletos)
    add = np.triu((P_skel - T_skel) > 0, k=1).sum()
    delete = np.triu((T_skel - P_skel) > 0, k=1).sum()

    # arestas com direção invertida
    rev = 0
    for i in range(d):
        for j in range(i + 1, d):
            if T_dir[i, j] == 1 and P_dir[j, i] == 1:
                rev += 1
            if T_dir[j, i] == 1 and P_dir[i, j] == 1:
                rev += 1

    return int(add + delete + rev)


def weight_errors(true_B, pred_B):
    # só calcula erros nas arestas que existem em ambos os grafos
    mask = (np.abs(true_B) > 0) & (np.abs(pred_B) > 0)
    if mask.sum() == 0:
        return np.nan, np.nan, 0
    diff = pred_B[mask] - true_B[mask]
    mae = np.mean(np.abs(diff))
    mse = np.mean(diff**2)
    return float(mae), float(mse), int(mask.sum())


def report_metrics(name, B_true, B_hat):
    prec, rec, f1 = compute_prf1(B_true, B_hat)
    shd = compute_shd(B_true, B_hat)
    mae, mse, n_edges = weight_errors(B_true, B_hat)
    mae_str = f"{mae:.3f}" if not np.isnan(mae) else "NA"
    mse_str = f"{mse:.3f}" if not np.isnan(mse) else "NA"
    print(
        f"{name:>16s} | Prec={prec:.3f}  Rec={rec:.3f}  F1={f1:.3f}  "
        f"SHD={shd:3d}  MAE={mae_str}  MSE={mse_str}  (n_edges={n_edges})"
    )


def run_lingam_lim(
    X, var_types, lambda1=0.1, w_threshold=0.1, only_global=False, is_poisson=False
):
    dis_con = np.array([[1 if t == "C" else 0 for t in var_types]], dtype=int)

    model = lingam.LiM(lambda1=lambda1, w_threshold=w_threshold)
    model.fit(X, dis_con=dis_con, only_global=only_global, is_poisson=is_poisson)

    return model.adjacency_matrix_.astype(float)


def run_direct_lingam(X):
    model = lingam.DirectLiNGAM(random_state=None)
    model.fit(X)
    W = model.adjacency_matrix_.astype(float)
    # LiNGAM retorna W (causa -> efeito), mas precisamos B = W^T
    return W.T


def run_benchmark(
    dataset,
    lambda1=LAMBDA1,
    threshold=THRESHOLD,
    only_global=ONLY_GLOBAL,
    note="",
):
    X = dataset["X"]
    B_true = dataset["B"]
    var_types = dataset["var_types"]
    n = dataset.get("n", X.shape[0])

    # para variáveis só contínuas, força only_global=True
    only_global_lim = only_global
    if all(t == "C" for t in var_types):
        only_global_lim = True

    B_lim = run_lingam_lim(
        X,
        var_types,
        lambda1=lambda1,
        w_threshold=threshold,
        only_global=only_global_lim,
        is_poisson=False,
    )

    B_lng = run_direct_lingam(X)
    np.fill_diagonal(B_lng, 0.0)

    print("\n" + "=" * 100)
    print(
        f"BASE: {note} | n={n} | d={B_true.shape[0]} | var_types={''.join(var_types)} "
        f"| lambda1={lambda1} | thr={threshold} | only_global={only_global}"
    )
    print("-" * 100)
    report_metrics("LiM (oficial)", B_true, B_lim)
    report_metrics("DirectLiNGAM", B_true, B_lng)

    # salvar grafos (opcional)
    if GENERATE_GRAPHS:
        safe_note = re.sub(r"[^A-Za-z0-9_-]+", "_", note).strip("_").lower()
        base = f"{safe_note}_n{n}_d{B_true.shape[0]}_{''.join(var_types)}"
        graphs_dir = os.path.join("graphs")
        save_graph(B_true, f"Ground truth ({''.join(var_types)})", os.path.join(graphs_dir, f"{base}_true.png"))
        save_graph(B_lim, "LiM (oficial)", os.path.join(graphs_dir, f"{base}_lim.png"))
        save_graph(B_lng, "DirectLiNGAM", os.path.join(graphs_dir, f"{base}_lingam.png"))


def run_all_benchmarks():
    dataset_types = [
        ("NUMÉRICA (só contínuas)", generate_numeric_data, N_NUM),
        ("CATEGÓRICA (todas binárias)", generate_categorical_data, N_CAT),
        ("MISTA (C + D)", generate_mixed_data, N_MIX),
    ]
    for note, generator, n_samples in dataset_types:
        dataset = generator(n=n_samples, seed=SEED)
        run_benchmark(
            dataset,
            lambda1=LAMBDA1,
            threshold=THRESHOLD,
            only_global=ONLY_GLOBAL,
            note=note,
        )


if __name__ == "__main__":
    run_all_benchmarks()
