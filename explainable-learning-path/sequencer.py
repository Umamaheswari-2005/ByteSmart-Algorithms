"""
EXPLAINABLE LEARNING PATH - NEURAL SEQUENCER

A neural network that reads the learner's recent *sequence* of learning steps and outputs a
probability for every candidate next topic.

Every step of the sequence is multi-dimensional:
    skill identity (one-hot)  +  accuracy, streak, completion, attempts, hints, response time,
    BKT mastery, practice volume  (+ a "step exists" flag)
and the whole window (the last SEQ_LEN steps) is fed to a feed-forward neural network together
with a few learner-level context scalars.

Why a windowed MLP and not an LSTM/GRU: it needs only scikit-learn (no PyTorch / CUDA install),
it trains in seconds on the ~11k transitions available, and with a window of 10 steps it sees
the same information a recurrent model would.  It is a neural network, but NOT a recurrent one.

This module knows nothing about BKT or the API: it only encodes arrays and fits/predicts.
"""
from __future__ import annotations

import copy

import numpy as np
from sklearn.metrics import log_loss
from sklearn.neural_network import MLPClassifier

SEQ_LEN = 10          # number of most recent learning steps given to the network
SK_STEPS = 4          # skill identity is one-hot encoded for the last SK_STEPS steps
STEP_CHANNELS = 10    # 9 scaled step features + 1 "step exists" flag
CTX_DIM = 6           # learner-level context scalars


def encode(num: np.ndarray, skl: np.ndarray, ctx: np.ndarray, n_codes: int) -> np.ndarray:
    """(N, SEQ_LEN, STEP_CHANNELS), (N, SEQ_LEN) int, (N, CTX_DIM) -> (N, D) float32 network input."""
    n = len(num)
    one_hot = np.zeros((n, SK_STEPS, n_codes), dtype=np.float32)
    last = skl[:, -SK_STEPS:]
    for j in range(SK_STEPS):
        one_hot[np.arange(n), j, last[:, j]] = 1.0
    return np.concatenate([one_hot.reshape(n, -1), num.reshape(n, -1).astype(np.float32),
                           ctx.astype(np.float32)], axis=1)


def fit_sequence_net(tr, va, n_classes: int, n_codes: int, none_code: int, seed: int = 42,
                     epochs: int = 80, patience: int = 10, skill_dropout: float = 0.10,
                     hidden=(128, 64), alpha: float = 1e-3):
    """tr / va = (num, skl, ctx, y).  Early stopping on validation log-loss; returns the best net.

    Skill dropout (randomly hiding skill identities during training) teaches the net a meaningful
    'unknown skill' input, which the explanation engine later uses to measure how much the
    curriculum position of the learner mattered.
    """
    rng = np.random.default_rng(seed)
    tr_num, tr_skl, tr_ctx, ytr = tr
    va_num, va_skl, va_ctx, yva = va
    classes = np.arange(n_classes)
    clf = MLPClassifier(hidden_layer_sizes=hidden, alpha=alpha, batch_size=128,
                        learning_rate_init=1e-3, random_state=seed)
    xva = encode(va_num, va_skl, va_ctx, n_codes)
    best, best_loss, best_ep, history = None, np.inf, 0, []
    for ep in range(1, epochs + 1):
        skl = tr_skl.copy()
        skl[rng.random(skl.shape) < skill_dropout] = none_code
        clf.partial_fit(encode(tr_num, skl, tr_ctx, n_codes), ytr, classes=classes)
        loss = log_loss(yva, clf.predict_proba(xva), labels=classes)
        history.append(loss)
        if loss < best_loss - 1e-4:
            best, best_loss, best_ep = copy.deepcopy(clf), loss, ep
        elif ep - best_ep >= patience:
            break
    return best, {"best_epoch": best_ep, "val_log_loss": float(best_loss), "epochs_run": ep}


def predict_proba(net, n_codes: int, num, skl, ctx) -> np.ndarray:
    return np.asarray(net.predict_proba(encode(num, skl, ctx, n_codes)))
