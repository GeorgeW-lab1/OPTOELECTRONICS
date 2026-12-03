"""
RANDOMIZED GUESS-AND-VERIFY SEARCH FOR SUBSET SUM
(Las Vegas style: exponential expected time, linear memory. NOT BPP.)

Complexity class, stated honestly
---------------------------------
* Uncapped run : never returns a wrong answer, but the number of samples is random.
                 Expected samples ~ 2^n / k  (k = number of solutions)  -> EXPONENTIAL TIME.
* Capped run   : one-sided error. A "found" answer is always correct (exact verifier);
                 a "not found" answer may be wrong, and with polynomially many samples it
                 is wrong with probability ~ 1 - poly/2^n.
* Space        : O(n) bits of memory to address a 2^n-subset search space.

Derived from the queue + probe counters of the earlier photonic timing simulator
(GUI, webcam, photonics, RC node, 74HC74 and delay line removed).

THE MASK (one convention used everywhere in this file)
------------------------------------------------------
A mask is an n-bit vector, one bit per item:  bit j == 1  <=>  items[j] is in the subset.
  * As an integer : bit j is (mask >> j) & 1, so items[0] is the LEAST significant bit.
  * As a string   : mask_str() prints items[0] on the LEFT, in the same order as the items
                    list, so the string reads like the list. (Python's format(mask, 'b')
                    would print it reversed, which is why we don't use it.)
  * n bits name one of 2^n subsets; the mask is the whole "candidate" being tested.

  Example, items = [5, 9, 12, 20], mask_str = "1010":
      items[0]=5  -> 1 (in)      items[1]=9  -> 0 (out)
      items[2]=12 -> 1 (in)      items[3]=20 -> 0 (out)      subset {5, 12}, sum 17

Mapping of terms
----------------
  RandomBitQueue contents (n bits) -> the mask of the candidate being tested
  verifier                         -> (sum of chosen items == target)
  match                            -> verifier returned True for this mask
  samples                          -> number of masks tried
"""
import argparse
import random
import time
from collections import deque


# --------------------------------------------------------------------------
# Mask helpers: the single place where mask <-> subset conversion is defined
# --------------------------------------------------------------------------

def mask_bit(mask: int, j: int) -> int:
    """Is items[j] in the subset?  (bit j of the integer mask)"""
    return (mask >> j) & 1


def mask_str(mask: int, n: int) -> str:
    """Mask as text, items[0] on the left (same order as the items list)."""
    return "".join(str(mask_bit(mask, j)) for j in range(n))


def mask_subset(items, mask: int):
    """The items selected by the mask."""
    return [v for j, v in enumerate(items) if mask_bit(mask, j)]


def mask_sum(items, mask: int) -> int:
    return sum(mask_subset(items, mask))


def describe_mask(items, mask: int, target=None) -> str:
    """Human-readable table: which items are in or out, running sum, and verdict."""
    n = len(items)
    lines = [f"mask = {mask_str(mask, n)}   (bit j = 1 means items[j] is IN; items[0] is leftmost)",
             f"{'j':>3} {'item':>10} {'bit':>4}  {'running sum':>12}"]
    running = 0
    for j, v in enumerate(items):
        b = mask_bit(mask, j)
        running += v if b else 0
        lines.append(f"{j:>3} {v:>10} {b:>4}  {running:>12}" + ("   <- in" if b else ""))
    lines.append(f"subset = {mask_subset(items, mask)}   sum = {running}")
    if target is not None:
        verdict = "MATCH" if running == target else f"no match (off by {running - target:+d})"
        lines.append(f"target = {target}   -> {verdict}")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Randomized search
# --------------------------------------------------------------------------

class RandomBitQueue:
    """Pre-filled random binary FIFO: one fresh bit in, oldest bit out per step.

    bits[j] pairs with items[j], so the queue IS the mask, stored as a deque.
    Each step shifts every bit one slot toward index 0, so consecutive masks
    share n-1 bits (shifted) rather than being independent draws.
    """

    def __init__(self, length: int, seed: int):
        self.length = length
        self.rng = random.Random(seed + 3)
        self.bits = deque(self.rng.randrange(2) for _ in range(length))

    def step(self) -> int:
        self.bits.append(self.rng.randrange(2))
        return self.bits.popleft()

    def mask(self) -> int:
        """Queue contents as an integer mask (bits[j] -> bit j)."""
        return sum(b << j for j, b in enumerate(self.bits))

# --------------------------------------------------------------------------
# Deterministic baseline
# --------------------------------------------------------------------------

def gray_code_exhaustive_search(items, target, trace=0):
    """Deterministic exhaustive baseline: O(2^n) time, O(n) memory, O(1) update per mask.

    Step i visits the mask g = i ^ (i >> 1) (the i-th Gray code). Consecutive Gray codes
    differ in exactly ONE bit, so each step adds or removes exactly one item:
        j  = index of the lowest set bit of i  -> the bit that flips
        on = bit j of g                        -> 1: add items[j],  0: remove items[j]
    The running total is updated in O(1) instead of re-summing the subset.
    Returns (mask or None, samples). With trace=K, prints the first K steps.
    """
    n, total, samples, g = len(items), 0, 1, 0
    if trace:
        print(f"  step {0:>3}: mask={mask_str(0, n)}  (empty subset)  total={total}")
    if target == 0:
        return 0, samples
    for i in range(1, 1 << n):
        j = (i & -i).bit_length() - 1
        g = i ^ (i >> 1)
        on = mask_bit(g, j)
        total += items[j] if on else -items[j]
        samples += 1
        if samples <= trace:
            action = f"add    items[{j}]={items[j]}" if on else f"remove items[{j}]={items[j]}"
            print(f"  step {i:>3}: mask={mask_str(g, n)}  flip bit {j}: {action:<22} total={total}")
        if total == target:
            return g, samples
    return None, samples


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Randomized guess-and-verify Subset Sum (exponential time, not BPP).")
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--max-samples", type=int, default=5_000_000_000,
                    help="cap makes the run one-sided-error; 'not found' is then not proof of no solution")
    ap.add_argument("--trace", type=int, default=0, metavar="K",
                    help="print the first K Gray-code steps (which bit flips, add/remove, running total)")
    a = ap.parse_args()

    rng = random.Random(a.seed)
    items = [rng.randrange(1, 10 ** 6) for _ in range(a.n)]
    hidden_mask = sum(rng.randrange(2) << j for j in range(a.n))
    target = mask_sum(items, hidden_mask)
    print(f"n={a.n}  search space=2^{a.n}={2 ** a.n:,}  target={target}")
    print(f"hidden mask (planted answer) = {mask_str(hidden_mask, a.n)}")
    print("note: other masks may also hit the target; any mask whose subset sums to it is valid\n")

    print()
    t = time.perf_counter()
    mask, samples = gray_code_exhaustive_search(items, target, trace=a.trace)
    print(f"[gray-code exhaustive]    samples={samples:,} ({time.perf_counter() - t:.2f}s)")
    if mask is not None:
        print(describe_mask(items, mask, target))
    else:
        print("no solution (exhaustive, conclusive)")


if __name__ == "__main__":
    main()
