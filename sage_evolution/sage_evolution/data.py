"""Dataset loading with leakage-safe splits and frozen PCA features.

MNIST / Fashion-MNIST are fetched from mirrors reachable in the sandbox (the
original SAGE script used sklearn.fetch_openml, whose host is not reachable
here). The raw IDX files are the canonical LeCun / Zalando files, so the
images are identical to the openml copies.

All feature extractors (PCA) are fit on TRAINING data only.
"""
import gzip
import hashlib
import os
import struct
import urllib.request

import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "data_cache")

MIRRORS = {
    "mnist": ["https://ossci-datasets.s3.amazonaws.com/mnist/",
              "https://storage.googleapis.com/cvdf-datasets/mnist/"],
    "fashion": ["https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/"
                "master/data/fashion/"],
}
FILES = {
    "train_x": "train-images-idx3-ubyte.gz", "train_y": "train-labels-idx1-ubyte.gz",
    "test_x": "t10k-images-idx3-ubyte.gz", "test_y": "t10k-labels-idx1-ubyte.gz",
}


def _unit(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


def _fetch(name, fname):
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, "%s_%s" % (name, fname))
    if os.path.exists(path):
        return path
    last = None
    for base in MIRRORS[name]:
        try:
            urllib.request.urlretrieve(base + fname, path)
            return path
        except Exception as e:                      # try the next mirror
            last = e
    raise RuntimeError("could not fetch %s/%s: %s" % (name, fname, last))


def _read_idx(path):
    with gzip.open(path, "rb") as f:
        magic, n = struct.unpack(">II", f.read(8))
        if magic == 2051:
            rows, cols = struct.unpack(">II", f.read(8))
            return np.frombuffer(f.read(), dtype=np.uint8).reshape(n, rows * cols)
        assert magic == 2049, magic
        return np.frombuffer(f.read(), dtype=np.uint8).astype(int)


def load_raw(name):
    """Return (Xtr uint8 [60000,784], ytr, Xte [10000,784], yte) for 'mnist'/'fashion'."""
    npz = os.path.join(CACHE, "%s_raw.npz" % name)
    if os.path.exists(npz):
        d = np.load(npz)
        return d["Xtr"], d["ytr"], d["Xte"], d["yte"]
    Xtr = _read_idx(_fetch(name, FILES["train_x"]))
    ytr = _read_idx(_fetch(name, FILES["train_y"]))
    Xte = _read_idx(_fetch(name, FILES["test_x"]))
    yte = _read_idx(_fetch(name, FILES["test_y"]))
    assert Xtr.shape == (60000, 784) and Xte.shape == (10000, 784)
    np.savez_compressed(npz, Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte)
    return Xtr, ytr, Xte, yte


def checksum(arr):
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()[:16]


def pca_features(Xfit, Xs, dim, seed):
    """Fit PCA on Xfit only (float in [0,1]); transform each array in Xs; unit-norm."""
    pca = PCA(n_components=dim, random_state=seed).fit(Xfit)
    return [_unit(pca.transform(X)) for X in Xs], pca


def load_split(name="mnist", dim=64, n_val=10000, seed=0, n_train=None):
    """Official train/test split; validation carved from TRAIN (stratified).

    Returns dict with unit-norm PCA features: Xtr, ytr, Xva, yva, Xte, yte.
    n_train (optional) subsamples the remaining training set (stratified).
    The test set is never used for fitting or selection anywhere in this package.
    """
    Xtr_raw, ytr_raw, Xte_raw, yte = load_raw(name)
    Xtr_raw = Xtr_raw.astype(np.float64) / 255.0
    Xte_raw = Xte_raw.astype(np.float64) / 255.0
    Xtr_raw, Xva_raw, ytr, yva = train_test_split(
        Xtr_raw, ytr_raw, test_size=n_val, random_state=seed, stratify=ytr_raw)
    if n_train is not None and n_train < len(ytr):
        Xtr_raw, _, ytr, _ = train_test_split(
            Xtr_raw, ytr, train_size=n_train, random_state=seed, stratify=ytr)
    (Xtr, Xva, Xte), _ = pca_features(Xtr_raw, [Xtr_raw, Xva_raw, Xte_raw], dim, seed)
    return dict(Xtr=Xtr, ytr=ytr, Xva=Xva, yva=yva, Xte=Xte, yte=yte,
                dim=dim, n_classes=10, name=name)


def load_sage_original(name="mnist", seed=42, train_per_class=2000, test_per_class=400,
                       pca_dim=64):
    """Replicates experiments/forgetting_benchmark.py::load_dataset('mnist') of the
    SAGE repository: pool the 70k images in the openml order (train then test),
    per-class shuffle with default_rng(seed), take 2000 train + 400 test per class,
    PCA-64 fit on the 20k train subset. (openml 'mnist_784' stores the 60k
    training images followed by the 10k test images in original order, which is
    what we reconstruct here from the IDX files.)"""
    Xtr_raw, ytr_raw, Xte_raw, yte_raw = load_raw(name)
    Xall = np.concatenate([Xtr_raw, Xte_raw]).astype(np.float64) / 255.0
    yall = np.concatenate([ytr_raw, yte_raw]).astype(int)
    rng = np.random.default_rng(seed)
    tr_idx, te_idx = [], []
    for c in range(10):
        ci = np.where(yall == c)[0]
        rng.shuffle(ci)
        tr_idx.extend(ci[:train_per_class])
        te_idx.extend(ci[train_per_class:train_per_class + test_per_class])
    tr_idx = np.array(tr_idx); te_idx = np.array(te_idx)
    pca = PCA(n_components=pca_dim, random_state=seed).fit(Xall[tr_idx])
    Xtr = _unit(pca.transform(Xall[tr_idx])); ytr = yall[tr_idx]
    Xte = _unit(pca.transform(Xall[te_idx])); yte = yall[te_idx]
    return Xtr, Xte, ytr, yte, pca_dim


def load_digits_split(seed, val_frac=0.0, test_frac=0.3):
    """sklearn Digits (1797 x 64 raw pixels), unit-norm, stratified split.
    val_frac=0 -> (Xtr, ytr, None, None, Xte, yte)."""
    d = load_digits()
    X = _unit(d.data.astype(np.float64)); y = d.target.astype(int)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_frac,
                                          random_state=seed, stratify=y)
    if val_frac > 0:
        Xtr, Xva, ytr, yva = train_test_split(
            Xtr, ytr, test_size=val_frac / (1 - test_frac), random_state=seed,
            stratify=ytr)
        return Xtr, ytr, Xva, yva, Xte, yte
    return Xtr, ytr, None, None, Xte, yte


def load_sage_original_mnist(**kw):
    return load_sage_original("mnist", **kw)
