import argparse
import csv
import itertools
from collections import deque
import numpy as np

NAMES = ('arrival_time', 'wavelength', 'polarisation', 'intensity')


def simulate(rng, count, limit, noise, independent=False):
    n = rng.integers(1, limit + 1, count)
    source = rng.integers(1, limit + 1, count) if independent else n
    # Synthetic, calibrated detector units, not a photon dynamics simulation.
    x = np.column_stack((source % 31, source % 37,
                         source % 17, source % 23)).astype(float)
    x += rng.normal(0, noise, x.shape)
    return n, x


def load_csv(path, limit):
    with open(path, newline='') as f:
        rows = list(csv.DictReader(f))
    n = np.array([int(r['number']) for r in rows])
    x = np.array([[float(r[k]) for k in NAMES] for r in rows])
    if not len(n) or np.any((n < 1) | (n > limit)) or not np.isfinite(x).all():
        raise ValueError('Invalid number or detector measurement')
    return n, x


class DPPCM:
    def __init__(self, limit, window, threshold, confidence):
        self.limit = limit
        self.window = window
        self.threshold = threshold
        self.confidence = confidence
        self.history = deque(maxlen=window)
        self.locked = False

    def fit(self, n, x):
        # Learn signatures from labelled calibration events only.
        counts = np.bincount(n, minlength=self.limit + 1)[1:]
        if np.any(counts < 2):
            raise ValueError('Calibration needs at least two examples of every number; increase --train')
        self.means = np.stack([np.bincount(n, weights=x[:, j], minlength=self.limit + 1)[1:] / counts for j in range(x.shape[1])], axis=1)
        residual = x - self.means[n - 1]
        self.sigma = np.maximum(np.sqrt(np.sum(residual**2, axis=0) / (len(n) - self.limit)), 1e-6)

    def decode(self, row, pair):
        idx = list(pair)
        z = (self.means[:, idx] - row[idx]) / self.sigma[idx]
        logits = -0.5 * np.sum(z*z, axis=1)
        p = np.exp(logits - logits.max())
        p /= p.sum()
        k = int(p.argmax())
        return k + 1, float(p[k]), p

    def discover(self, n, x):
        best = (-1, -1.0)
        for pair in itertools.combinations(range(x.shape[1]), 2):
            correct = 0
            loss = 0.0
            for actual, row in zip(n, x):
                pred, _, p = self.decode(row, pair)
                correct += pred == actual
                loss -= np.log(max(p[actual-1], 1e-300))
            score = (correct / len(n), -loss / len(n))
            print(f'PAIR {NAMES[pair[0]]:14s} + {NAMES[pair[1]]:14s} accuracy={score[0]:8.3%} logloss={-score[1]:.4f}')
            if score > best:
                best, self.pair = score, pair
        print('SELECTED:', *(NAMES[j] for j in self.pair))

    def predict(self, row):
        pred, conf, p = self.decode(row, self.pair)
        # Posterior expected values of the unobserved channels.
        remaining = {NAMES[j]: float(p @ self.means[:, j]) for j in range(len(NAMES)) if j not in self.pair}
        accepted = self.locked and conf >= self.confidence
        return pred, conf, accepted, remaining

    def observe(self, actual, row, pred, conf):
        a, b = self.pair
        z = np.abs((row - self.means[actual-1]) / self.sigma)
        self.history.append((z[a] <= 3, z[b] <= 3, pred == actual, pred == actual and conf >= self.confidence))
        scores = np.mean(self.history, axis=0)
        self.locked = len(self.history) == self.window and min(scores) >= self.threshold
        return scores


def run(args, rng, independent=False, data=None):
    print('\n===', 'CSV DATA' if data is not None else ('INDEPENDENT CONTROL' if independent else 'CORRELATED PHYSICAL SIMULATION'), '===')
    if data is None:
        # Balanced calibration ensures all candidate numbers are represented.
        if args.train < 2 * args.limit:
            raise ValueError('--train must be at least twice --limit')
        n = np.resize(np.arange(1, args.limit+1), args.train)
        rng.shuffle(n)
        source = rng.integers(1, args.limit+1, len(n)) if independent else n
        x = np.column_stack([source % k for k in (31,37,17,23)]).astype(float)
        x += rng.normal(0, args.noise, x.shape)
        nv, xv = simulate(rng, args.validation, args.limit, args.noise, independent)
        nt, xt = simulate(rng, args.events, args.limit, args.noise, independent)
    else:
        n_all, x_all = data
        a, b = args.train, args.train + args.validation
        if len(n_all) <= b:
            raise ValueError('CSV must contain calibration, validation and test rows')
        n, x = n_all[:a], x_all[:a]
        nv, xv = n_all[a:b], x_all[a:b]
        nt, xt = n_all[b:], x_all[b:]
    model = DPPCM(args.limit, args.window, args.threshold, args.confidence)
    model.fit(n, x)
    model.discover(nv, xv)
    correct = accepted = accepted_correct = baseline = 0
    squared = np.zeros(len(NAMES))
    locks = unlocks = 0
    for i, (actual, row) in enumerate(zip(nt, xt), 1):
        pred, conf, use, remaining = model.predict(row)
        correct += pred == actual
        accepted += use
        accepted_correct += use and pred == actual
        baseline += rng.integers(1, args.limit+1) == actual
        for name, value in remaining.items():
            j = NAMES.index(name)
            squared[j] += (value-row[j])**2
        old = model.locked
        scores = model.observe(actual, row, pred, conf)
        locks += not old and model.locked
        unlocks += old and not model.locked
        if i % args.display == 0 or old != model.locked or i == len(nt):
            print(f'Event={i:06d} | Actual={actual:04d} | Candidate={pred:04d} | Confidence={conf:8.3%} | PA={scores[0]:7.2%} | PB={scores[1]:7.2%} | Joint={scores[2]:7.2%} | Lock={model.locked} | Output={pred if use else "ABSTAIN"}')
    print(f'Events={len(nt)} | Forced accuracy={correct/len(nt):.4%} | Random baseline observed={baseline/len(nt):.4%} | Uniform theoretical={1/args.limit:.4%}')
    print(f'Accepted={accepted} | Coverage={accepted/len(nt):.2%} | Locks={locks} | Unlocks={unlocks}')
    print('Accepted accuracy:', f'{accepted_correct/accepted:.4%}' if accepted else 'undefined (abstained)')
    for j in range(len(NAMES)):
        if j not in model.pair:
            print(f'Unobserved {NAMES[j]} RMSE={np.sqrt(squared[j]/len(nt)):.4f}')


def main():
    p = argparse.ArgumentParser(description='Non-Markovian dual persistent physical correlation model')
    p.add_argument('--limit', type=int, default=1000)
    p.add_argument('--train', type=int, default=20000)
    p.add_argument('--validation', type=int, default=2000)
    p.add_argument('--events', type=int, default=5000)
    p.add_argument('--noise', type=float, default=0.12)
    p.add_argument('--window', type=int, default=200)
    p.add_argument('--threshold', type=float, default=0.98)
    p.add_argument('--confidence', type=float, default=0.95)
    p.add_argument('--display', type=int, default=500)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--csv')
    a = p.parse_args()
    if min(a.limit,a.train,a.validation,a.events,a.window,a.display) < 1 or a.noise <= 0 or not 0 < a.threshold <= 1 or not 0 < a.confidence <= 1:
        p.error('Invalid model parameters')
    rng = np.random.default_rng(a.seed)
    if a.csv:
        run(a, rng, data=load_csv(a.csv,a.limit))
    else:
        run(a,rng)
        run(a,rng,independent=True)

if __name__ == '__main__':
    main()
