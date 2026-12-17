#!/usr/bin/env python3
"""Futoshiki Blitz solver.

Reads a batch of Futoshiki puzzles and writes the solved grids.
Two modes:
  * If /input contains *.in files, solve each to /output/<stem>.out.
  * Otherwise read stdin and write stdout.

Speed: whole-input int parsing, bitmask row/column occupancy, per-cell
candidate masks tightened by longest-chain inequality bounds, and
minimum-remaining-values cell selection with early failure on any
zero-candidate cell.
"""

import os
import sys

# Popcount for masks of up to 8 bits (values 1..8).
POPCOUNT = [bin(i).count("1") for i in range(256)]


def solve_puzzle(n, grid, edges):
    """Solve one puzzle in place. grid is a flat list of n*n ints.

    edges is a list of (a, b) flat indices meaning grid[a] < grid[b].
    Returns True on success (unique solution guaranteed by the spec).
    """
    size = n * n
    full = (1 << n) - 1

    # Inequality adjacency: gt[i] = cells that must exceed i,
    # lt[i] = cells that must be below i.
    gt = [[] for _ in range(size)]
    lt = [[] for _ in range(size)]
    for a, b in edges:
        gt[a].append(b)
        lt[b].append(a)

    # Longest-chain bounds: lo[i]/hi[i] are the tightest value bounds
    # implied by inequality chains through i (chain length <= n).
    lo = [1] * size
    hi = [n] * size
    for _ in range(n):
        changed = False
        for a, b in edges:
            if lo[b] < lo[a] + 1:
                lo[b] = lo[a] + 1
                changed = True
            if hi[a] > hi[b] - 1:
                hi[a] = hi[b] - 1
                changed = True
        if not changed:
            break

    # Static per-cell bound mask from lo/hi.
    bound_mask = [0] * size
    for i in range(size):
        m = 0
        for v in range(lo[i], hi[i] + 1):
            m |= 1 << (v - 1)
        bound_mask[i] = m

    row_of = [i // n for i in range(size)]
    col_of = [i % n for i in range(size)]
    row_mask = [0] * n
    col_mask = [0] * n
    empties = []
    for i, v in enumerate(grid):
        if v:
            bit = 1 << (v - 1)
            row_mask[row_of[i]] |= bit
            col_mask[col_of[i]] |= bit
        else:
            empties.append(i)

    popcount = POPCOUNT
    # Inequality degree per cell, used to break MRV ties toward the
    # most constrained cell.
    degree = [len(gt[i]) + len(lt[i]) for i in range(size)]
    cand = [0] * size  # candidate mask per cell, refreshed each node
    rows_cells = [[r * n + c for c in range(n)] for r in range(n)]
    cols_cells = [[r * n + c for r in range(n)] for c in range(n)]

    def search(remaining):
        if remaining == 0:
            return True
        # MRV: pick the empty cell with fewest candidates,
        # breaking ties by highest inequality degree.
        best = -1
        best_mask = 0
        best_cnt = n + 1
        best_deg = -1
        for i in empties:
            if grid[i]:
                continue
            # bound_mask is already a subset of the full mask.
            mask = bound_mask[i] & ~row_mask[row_of[i]] & ~col_mask[col_of[i]]
            # Tighten against assigned inequality neighbours.
            for j in gt[i]:
                v = grid[j]
                if v:
                    mask &= (1 << (v - 1)) - 1  # values < v
            for j in lt[i]:
                v = grid[j]
                if v:
                    mask &= full ^ ((1 << v) - 1)  # values > v
            cand[i] = mask
            cnt = popcount[mask]
            if cnt == 0:
                return False
            if cnt < best_cnt or (cnt == best_cnt and degree[i] > best_deg):
                best_cnt = cnt
                best_deg = degree[i]
                best = i
                best_mask = mask
                if cnt == 1:
                    break
        if best_cnt > 1:
            # Hidden singles / dead values: in each row and column,
            # every missing value needs at least one candidate cell;
            # exactly one candidate cell forces that placement.
            for cells in rows_cells + cols_cells:
                counts = [0] * (n + 1)
                where = [0] * (n + 1)
                for i in cells:
                    if grid[i]:
                        continue
                    m = cand[i]
                    while m:
                        lsb = m & -m
                        m ^= lsb
                        v = lsb.bit_length()
                        counts[v] += 1
                        where[v] = i
                for v in range(1, n + 1):
                    if counts[v] == 0:
                        # Value already placed in this line, or dead end.
                        if not any(grid[i] == v for i in cells):
                            return False
                    elif counts[v] == 1:
                        best = where[v]
                        best_mask = 1 << (v - 1)
                        best_cnt = 1
                        break
                if best_cnt == 1:
                    break
        r = row_of[best]
        c = col_of[best]
        mask = best_mask
        while mask:
            lsb = mask & -mask
            mask ^= lsb
            grid[best] = lsb.bit_length()  # bit v-1 set -> value v
            row_mask[r] |= lsb
            col_mask[c] |= lsb
            if search(remaining - 1):
                return True
            row_mask[r] ^= lsb
            col_mask[c] ^= lsb
            grid[best] = 0
        return False

    return search(len(empties))


def solve_text(data):
    """Solve every puzzle in `data` (bytes) and return output text."""
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    pos = 0
    t = nums[pos]
    pos += 1
    out_lines = []
    for _ in range(t):
        n = nums[pos]
        k = nums[pos + 1]
        pos += 2
        size = n * n
        grid = nums[pos:pos + size]
        pos += size
        edges = []
        for _ in range(k):
            r1, c1, r2, c2 = nums[pos], nums[pos + 1], nums[pos + 2], nums[pos + 3]
            pos += 4
            edges.append((r1 * n + c1, r2 * n + c2))
        solve_puzzle(n, grid, edges)
        for r in range(n):
            out_lines.append(" ".join(map(str, grid[r * n:(r + 1) * n])))
    return "\n".join(out_lines) + ("\n" if out_lines else "")


def main():
    input_dir = "/input"
    files = []
    if os.path.isdir(input_dir):
        files = sorted(f for f in os.listdir(input_dir) if f.endswith(".in"))
    if files:
        os.makedirs("/output", exist_ok=True)
        for name in files:
            with open(os.path.join(input_dir, name), "rb") as fh:
                result = solve_text(fh.read())
            stem = name[:-3]
            with open(os.path.join("/output", stem + ".out"), "w") as fh:
                fh.write(result)
    else:
        sys.stdout.write(solve_text(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
