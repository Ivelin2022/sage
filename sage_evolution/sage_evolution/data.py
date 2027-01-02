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


N_CLASSES = {"mnist": 10, "fashion": 10, "cifar10": 10, "cifar100": 100}
CIFAR_TARBALLS = {"cifar10": "cifar-10-python.tar.gz", "cifar100": "cifar-100-python.tar.gz"}
CIFAR_SHA256 = {"cifar10": "6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce",
                "cifar100": "85cd44d02ba6437773c5bbd22e183051d648de2e7d6b014e1ef29b855ba677a7"}


def _load_cifar(name):
    """CIFAR-10 / CIFAR-100 (fine labels) from the official python tarball, which must
    be in data_cache/cifar/ (https://www.cs.toronto.edu/~kriz/). The archive checksum
    is verified against the published SHA-256 before unpickling. Images are returned
    as uint8 [n, 3072] in CHW order exactly as stored."""
    import pickle, tarfile
    path = os.path.join(CACHE, "cifar", CIFAR_TARBALLS[name])
    if not os.path.exists(path):
        raise RuntimeError("missing %s; download it from https://www.cs.toronto.edu/~kriz/" % path)
    h = hashlib.sha256(open(path, "rb").read()).hexdigest()
    assert h == CIFAR_SHA256[name], "checksum mismatch for %s: %s" % (path, h)
    lab_key = b"labels" if name == "cifar10" else b"fine_labels"
    tr_x, tr_y, te_x, te_y = [], [], [], []
    with tarfile.open(path, "r:gz") as tf:
        for m in tf.getmembers():
            base = os.path.basename(m.name)
            is_tr = base.startswith("data_batch") or base == "train"
            is_te = base == "test_batch" or base == "test"
            if not (is_tr or is_te):
                continue
            d = pickle.load(tf.extractfile(m), encoding="bytes")
            (tr_x if is_tr else te_x).append(d[b"data"]); (tr_y if is_tr else te_y).extend(d[lab_key])
    Xtr = np.concatenate(tr_x).astype(np.uint8); Xte = np.concatenate(te_x).astype(np.uint8)
    return Xtr, np.array(tr_y, int), Xte, np.array(te_y, int)


def split_name(name):
    """'cifar10_rc' -> ('cifar10', 'rconv'); 'mnist' -> ('mnist', 'pixels')."""
    if name.endswith("_rc"):
        return name[:-3], "rconv"
    return name, "pixels"


def rconv_features(base, n_filters=256, patch=6, n_patches=100000, seed=0, chunk=500):
    """Frozen, label-free convolutional features for CIFAR (Coates, Ng & Lee 2011,
    single layer): 6x6 patches from the official TRAINING images, per-patch contrast
    normalisation, ZCA whitening, k-means dictionary of n_filters centroids, soft-
    threshold activation max(0, |w.x| - 0.25), sum-pooling over the four image quadrants
    -> 4 * n_filters features. Nothing here sees a label or a test image; the test
    images are only transformed. Cached as data_cache/<base>_rconv.npz (float32)."""
    npz = os.path.join(CACHE, "%s_rconv.npz" % base)
    if os.path.exists(npz):
        d = np.load(npz)
        return d["Xtr"], d["ytr"], d["Xte"], d["yte"]
    import torch
    from sklearn.cluster import KMeans
    torch.set_num_threads(2)
    Xtr_u8, ytr, Xte_u8, yte = load_raw(base)
    rng = np.random.default_rng(seed)
    side = 32
    imgs = Xtr_u8.reshape(-1, 3, side, side).astype(np.float32) / 255.0
    # --- dictionary from random training patches
    ii = rng.integers(0, len(imgs), n_patches); rr = rng.integers(0, side - patch + 1, n_patches)
    cc = rng.integers(0, side - patch + 1, n_patches)
    P = np.stack([imgs[i, :, r:r + patch, c:c + patch].ravel() for i, r, c in zip(ii, rr, cc)])
    P = (P - P.mean(1, keepdims=True)) / np.sqrt(P.var(1, keepdims=True) + 0.01)
    mu = P.mean(0); C = np.cov((P - mu).T)
    U, S, _ = np.linalg.svd(C)
    ZCA = (U / np.sqrt(S + 0.1)) @ U.T
    Pw = (P - mu) @ ZCA
    km = KMeans(n_filters, n_init=1, max_iter=50, random_state=seed).fit(Pw)
    W = km.cluster_centers_.astype(np.float32)                  # [F, 108]
    W /= np.linalg.norm(W, axis=1, keepdims=True) + 1e-8
    # --- convolve, threshold, quadrant-pool
    mu_t = torch.tensor(mu, dtype=torch.float32); ZCA_t = torch.tensor(ZCA, dtype=torch.float32)
    W_t = torch.tensor(W)
    out_side = side - patch + 1; half = out_side // 2

    def transform(X_u8):
        feats = []
        for a in range(0, len(X_u8), chunk):
            x = torch.tensor(X_u8[a:a + chunk].reshape(-1, 3, side, side), dtype=torch.float32) / 255.0
            pt = torch.nn.functional.unfold(x, patch)            # [B, 108, L]
            pt = pt.transpose(1, 2)                              # [B, L, 108]
            pt = (pt - pt.mean(2, keepdim=True)) / torch.sqrt(pt.var(2, unbiased=False, keepdim=True) + 0.01)
            pt = (pt - mu_t) @ ZCA_t
            act = torch.relu((pt @ W_t.T).abs() - 0.25)          # [B, L, F]
            act = act.view(-1, out_side, out_side, n_filters)
            q = [act[:, :half, :half].sum((1, 2)), act[:, :half, half:].sum((1, 2)),
                 act[:, half:, :half].sum((1, 2)), act[:, half:, half:].sum((1, 2))]
            feats.append(torch.cat(q, 1).numpy())
        return np.concatenate(feats).astype(np.float32)

    Ftr = transform(Xtr_u8); Fte = transform(Xte_u8)
    np.savez_compressed(npz, Xtr=Ftr, ytr=ytr, Xte=Fte, yte=yte)
    return Ftr, ytr, Fte, yte


def load_inputs(name):
    """Raw inputs for a dataset name: pixels in [0,1] or rconv features (standardised
    with TRAIN statistics)."""
    base, feat = split_name(name)
    if feat == "pixels":
        Xtr, ytr, Xte, yte = load_raw(base)
        return Xtr.astype(np.float64) / 255.0, ytr, Xte.astype(np.float64) / 255.0, yte
    Xtr, ytr, Xte, yte = rconv_features(base)
    m = Xtr.mean(0); sd = Xtr.std(0) + 1e-6
    return (Xtr - m) / sd, ytr, (Xte - m) / sd, yte


def load_raw(name):
    """Return (Xtr uint8, ytr, Xte, yte): [60000,784]/[10000,784] for 'mnist'/'fashion',
    [50000,3072]/[10000,3072] for 'cifar10'/'cifar100'."""
    npz = os.path.join(CACHE, "%s_raw.npz" % name)
    if os.path.exists(npz):
        d = np.load(npz)
        return d["Xtr"], d["ytr"], d["Xte"], d["yte"]
    if name in CIFAR_TARBALLS:
        Xtr, ytr, Xte, yte = _load_cifar(name)
        assert Xtr.shape == (50000, 3072) and Xte.shape == (10000, 3072)
        np.savez_compressed(npz, Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte)
        return Xtr, ytr, Xte, yte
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
    Xtr_raw, ytr_raw, Xte_raw, yte = load_inputs(name)
    Xtr_raw, Xva_raw, ytr, yva = train_test_split(
        Xtr_raw, ytr_raw, test_size=n_val, random_state=seed, stratify=ytr_raw)
    if n_train is not None and n_train < len(ytr):
        Xtr_raw, _, ytr, _ = train_test_split(
            Xtr_raw, ytr, train_size=n_train, random_state=seed, stratify=ytr)
    if dim is None or dim >= Xtr_raw.shape[1]:   # no PCA: unit-normalised raw inputs
        Xtr, Xva, Xte = _unit(Xtr_raw), _unit(Xva_raw), _unit(Xte_raw); dim = Xtr_raw.shape[1]
    else:
        (Xtr, Xva, Xte), _ = pca_features(Xtr_raw, [Xtr_raw, Xva_raw, Xte_raw], dim, seed)
    return dict(Xtr=Xtr, ytr=ytr, Xva=Xva, yva=yva, Xte=Xte, yte=yte,
                dim=dim, n_classes=N_CLASSES[split_name(name)[0]], name=name)


def load_sage_original(name="mnist", seed=42, train_per_class=None, test_per_class=None,
                       pca_dim=64):
    """Replicates experiments/forgetting_benchmark.py::load_dataset('mnist') of the
    SAGE repository: pool the 70k images in the openml order (train then test),
    per-class shuffle with default_rng(seed), take 2000 train + 400 test per class,
    PCA-64 fit on the 20k train subset. (openml 'mnist_784' stores the 60k
    training images followed by the 10k test images in original order, which is
    what we reconstruct here from the IDX files.)"""
    # CIFAR-100 has only 600 images per class, so it gets 500 + 100 instead of 2000 + 400.
    base = split_name(name)[0]
    if train_per_class is None:
        train_per_class = 500 if base == "cifar100" else 2000
    if test_per_class is None:
        test_per_class = 100 if base == "cifar100" else 400
    Xtr_raw, ytr_raw, Xte_raw, yte_raw = load_inputs(name)
    Xall = np.concatenate([Xtr_raw, Xte_raw]).astype(np.float64)
    yall = np.concatenate([ytr_raw, yte_raw]).astype(int)
    rng = np.random.default_rng(seed)
    tr_idx, te_idx = [], []
    for c in range(N_CLASSES[base]):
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
