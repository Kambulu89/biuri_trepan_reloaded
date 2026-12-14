"""Aceleração exata (otimização 1): _information_gain igual bit a bit à versão anterior em máscaras booleanas, não booleanas e casos limite."""
import numpy as np

from core import trepan_original as T


def _old(y, mask, classes):
    # Cópia literal da versão anterior (antes da otimização), usada como referência.
    if len(y) == 0 or not np.any(mask) or np.all(mask):
        return 0.0
    mask_arr = mask
    if getattr(mask_arr, "dtype", None) != np.bool_ or len(mask_arr) != len(y):
        return T._information_gain_legacy(y, mask, classes)
    cache = T._class_codes(y, classes)
    if cache is None:
        return T._information_gain_legacy(y, mask, classes)
    n = len(y)
    k = len(cache["counts"])
    left = np.bincount(cache["codes"][mask_arr], minlength=k).astype(float)
    right = cache["counts"] - left
    n_left = int(np.count_nonzero(mask_arr))
    memo = cache["entropy_memo"]
    key_l, key_r = left.tobytes(), right.tobytes()
    h_left = memo.get(key_l)
    if h_left is None:
        h_left = memo[key_l] = T._entropy_from_counts(left)
    h_right = memo.get(key_r)
    if h_right is None:
        h_right = memo[key_r] = T._entropy_from_counts(right)
    return float(cache["entropy"] - n_left / n * h_left - (n - n_left) / n * h_right)


def _outcome(fn, y, m, classes):
    """Resultado ou tipo de exceção: o comportamento tem de ser idêntico, incluindo erros."""
    T._CLASS_CODE_CACHE.update(y=None)
    try:
        return ("ok", fn(y, m, classes))
    except Exception as exc:  # noqa: BLE001
        return ("erro", type(exc).__name__)


def test_bit_identical_on_random_and_edge_masks():
    rng = np.random.default_rng(0)
    for k in (2, 3, 7):
        classes = np.arange(k)
        for n in (1, 2, 5, 50, 400):
            y = rng.integers(0, k, n)
            masks = [rng.random(n) < p for p in (0.0, 0.1, 0.5, 0.9, 1.0)]
            masks += [np.zeros(n, bool), np.ones(n, bool), (rng.random(n) < 0.5).astype(int), list(rng.random(n) < 0.5)]
            for m in masks:
                a, b = _outcome(_old, y, m, classes), _outcome(T._information_gain, y, m, classes)
                assert a == b or (a[0] == "ok" and a[1] != a[1] and b[1] != b[1]), (k, n, a, b)


def test_empty_and_non_sorted_classes():
    assert T._information_gain(np.array([]), np.array([], bool), np.arange(2)) == 0.0
    y = np.array(["b", "a", "b", "a"]); m = np.array([True, False, True, False])
    assert T._information_gain(y, m, np.array(["b", "a"])) == _old(y, m, np.array(["b", "a"]))
