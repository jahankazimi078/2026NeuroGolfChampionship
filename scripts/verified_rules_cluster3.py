"""Verified numpy reference rules for unsolved-task cluster 3 (agent batch 3/3).

Each fXXX(grid)->grid function reproduces task XXX exactly on ALL examples
(train + test + arc-gen), verified by running this file:

    .venv/bin/python scripts/verified_rules_cluster3.py

Verified tasks (29): 275 279 280 281 284 286 287 303 306 310 312 313 324 328
                     338 340 349 350 358 364 367 370 377 379 382 383 387 390 400
Not verified / no exact rule found: 255 (partial hypothesis), 285, 366 (skipped, object-stamping).
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent / "data/raw/neurogolf-2026"


# ---------- helpers ----------

def _components(mask, conn=4):
    H, W = mask.shape
    offs = [(1,0),(-1,0),(0,1),(0,-1)] if conn == 4 else \
           [(dr,dc) for dr in (-1,0,1) for dc in (-1,0,1) if (dr,dc) != (0,0)]
    lab = np.zeros(mask.shape, dtype=int); nl = 0; comps = {}
    for r, c in np.argwhere(mask):
        if lab[r, c]:
            continue
        nl += 1; lab[r, c] = nl; stack = [(r, c)]; cells = []
        while stack:
            rr, cc = stack.pop(); cells.append((rr, cc))
            for dr, dc in offs:
                r2, c2 = rr+dr, cc+dc
                if 0 <= r2 < H and 0 <= c2 < W and mask[r2, c2] and not lab[r2, c2]:
                    lab[r2, c2] = nl; stack.append((r2, c2))
        comps[nl] = cells
    return lab, comps


def _flood(allowed, seed):
    """4-connected flood fill of `seed` within `allowed`."""
    H, W = allowed.shape
    cur = seed & allowed
    while True:
        pad = np.zeros((H+2, W+2), dtype=bool); pad[1:-1, 1:-1] = cur
        nxt = cur | pad[:-2,1:-1] | pad[2:,1:-1] | pad[1:-1,:-2] | pad[1:-1,2:]
        nxt &= allowed
        if (nxt == cur).all():
            return cur
        cur = nxt


# ---------- verified rules ----------

def f303(g):
    """All-zero rows/cols -> color 2."""
    o = g.copy()
    o[(g == 0).all(axis=1), :] = 2
    o[:, (g == 0).all(axis=0)] = 2
    return o


def f312(g):
    """Color-5 cells take the color found in column 0 of their row."""
    o = g.copy()
    m = g == 5
    o[m] = np.broadcast_to(g[:, :1], g.shape)[m]
    return o


def f287(g):
    """16x16 grid with 8-fold symmetry, one corrupted block: majority vote
    over the 8 symmetry transforms repairs it (argmax tie -> lowest color)."""
    counts = np.zeros((10,) + g.shape)
    for t in (g, g[::-1], g[:, ::-1], g[::-1, ::-1],
              g.T, g.T[::-1], g.T[:, ::-1], g.T[::-1, ::-1]):
        for c in range(10):
            counts[c] += t == c
    return counts.argmax(axis=0)


def f400(g):
    """24x24 8-fold-symmetric pattern with a 5x5 corrupt block of color 1.
    Repair via majority over symmetry transforms ignoring corrupt cells,
    output = repaired 5x5 crop at the block bbox."""
    mask = g == 1
    counts = np.zeros((10,) + g.shape)
    def T(x):
        return (x, x[::-1], x[:, ::-1], x[::-1, ::-1],
                x.T, x.T[::-1], x.T[:, ::-1], x.T[::-1, ::-1])
    for img, vm in zip(T(g), T(~mask)):
        for c in range(10):
            counts[c] += (img == c) * vm
    rep = counts.argmax(axis=0)
    rs, cs = np.where(mask)
    return rep[rs.min():rs.max()+1, cs.min():cs.max()+1]


def f306(g):
    """Grid sectioned by full 4-lines (row 9 / cols 9,19); overlay the union of
    all sections' content and copy it into every section."""
    H, W = g.shape
    rl = (g == 4).all(axis=1); cl = (g == 4).all(axis=0)
    def sections(lines, n):
        secs, s = [], 0
        for i in range(n):
            if lines[i]:
                if i > s: secs.append((s, i))
                s = i + 1
        if s < n: secs.append((s, n))
        return secs
    rs, cs = sections(rl, H), sections(cl, W)
    h, w = rs[0][1]-rs[0][0], cs[0][1]-cs[0][0]
    acc = np.zeros((h, w), dtype=g.dtype)
    for a, b in rs:
        for c, d in cs:
            acc = np.where(acc == 0, g[a:b, c:d], acc)
    out = g.copy()
    for a, b in rs:
        for c, d in cs:
            out[a:b, c:d] = acc
    return out


def f350(g):
    """Cell -> 8 iff it is 0 and lies between two 1s in its row or column."""
    m = g == 1
    L = np.maximum.accumulate(m, axis=1)
    R = np.maximum.accumulate(m[:, ::-1], axis=1)[:, ::-1]
    U = np.maximum.accumulate(m, axis=0)
    D = np.maximum.accumulate(m[::-1], axis=0)[::-1]
    o = g.copy()
    o[(~m) & ((L & R) | (U & D)) & (g == 0)] = 8
    return o


def f338(g):
    """0-cells enclosed by 2-rectangles -> 3; all 2s erased."""
    H, W = g.shape
    free = g != 2
    seed = np.zeros_like(free)
    seed[0], seed[-1] = free[0], free[-1]
    seed[:, 0] |= free[:, 0]; seed[:, -1] |= free[:, -1]
    reach = _flood(free, seed)
    o = np.zeros_like(g)
    o[free & ~reach] = 3
    return o


def f279(g):
    """Color-1 components (4-conn) that enclose at least one background-9 cell
    are recolored 8 (enclosure = 9-cells unreachable from the border)."""
    H, W = g.shape
    free = g == 9
    seed = np.zeros_like(free)
    seed[0], seed[-1] = free[0], free[-1]
    seed[:, 0] |= free[:, 0]; seed[:, -1] |= free[:, -1]
    enclosed = free & ~_flood(free, seed)
    ones = g == 1
    pad = np.zeros((H+2, W+2), dtype=bool); pad[1:-1, 1:-1] = enclosed
    near = np.zeros_like(enclosed)
    for dr, dc in ((1,0),(-1,0),(0,1),(0,-1)):
        near |= pad[1+dr:H+1+dr, 1+dc:W+1+dc]
    cur = ones & near
    while True:  # grow within ones, 4-conn
        pad = np.zeros((H+2, W+2), dtype=bool); pad[1:-1, 1:-1] = cur
        nxt = cur | pad[:-2,1:-1] | pad[2:,1:-1] | pad[1:-1,:-2] | pad[1:-1,2:]
        nxt &= ones
        if (nxt == cur).all():
            break
        cur = nxt
    o = g.copy(); o[cur] = 8
    return o


def f286(g):
    """Noise maze (one noise color) + two rare marker colors. Flood 4-conn from
    marker cells through 0s; paint reached 0-cells by (i+j) parity using the
    parity->color map defined by the marker cells themselves."""
    vals, counts = np.unique(g, return_counts=True)
    nz = sorted([(int(c), int(n)) for c, n in zip(vals, counts) if c != 0],
                key=lambda x: -x[1])
    mk = [c for c, _ in nz[1:]]
    pmap = {}
    for c in mk:
        for r, cc in np.argwhere(g == c):
            pmap[(r + cc) % 2] = c
    free = g == 0
    src = np.isin(g, mk)
    reach = _flood(free | src, src)
    o = g.copy()
    ii, jj = np.indices(g.shape)
    for p, c in pmap.items():
        o[reach & free & ((ii + jj) % 2 == p)] = c
    return o


def f367(g):
    """5-line maze with boxes: fill a 0-region with 4 iff it is a filled
    rectangle, every in-grid 4-neighbour outside it is 5, and none of the 8
    'wall end extension' cells just beyond the surrounding ring's line ends
    is a 5 (off-grid counts as satisfied)."""
    H, W = g.shape
    _, comps = _components(g == 0, 4)
    o = g.copy()
    is5 = lambda r, c: 0 <= r < H and 0 <= c < W and g[r, c] == 5
    for cells in comps.values():
        rs = [r for r, _ in cells]; cs = [c for _, c in cells]
        r0, r1, c0, c1 = min(rs), max(rs), min(cs), max(cs)
        if (r1-r0+1)*(c1-c0+1) != len(cells):
            continue
        cellset = set(cells)
        if any(0 <= r+dr < H and 0 <= c+dc < W and (r+dr, c+dc) not in cellset
               and g[r+dr, c+dc] != 5
               for r, c in cells for dr, dc in ((1,0),(-1,0),(0,1),(0,-1))):
            continue
        ends = [(r0-1,c0-2),(r0-1,c1+2),(r1+1,c0-2),(r1+1,c1+2),
                (r0-2,c0-1),(r0-2,c1+1),(r1+2,c0-1),(r1+2,c1+1)]
        if any(is5(r, c) for r, c in ends):
            continue
        for r, c in cells:
            o[r, c] = 4
    return o


def f328(g):
    """2-3 corner dots: each cell takes the color of the closest dot
    (Chebyshev; ties broken by Manhattan; full tie -> 0) if that Chebyshev
    distance is even, else stays 0."""
    pos = np.argwhere(g != 0)
    ii, jj = np.indices(g.shape)
    D, M, cols = [], [], []
    for r, c in pos:
        D.append(np.maximum(np.abs(ii-r), np.abs(jj-c)))
        M.append(np.abs(ii-r) + np.abs(jj-c))
        cols.append(g[r, c])
    D, M = np.stack(D), np.stack(M)
    dmin = D.min(axis=0)
    Mm = np.where(D == dmin[None], M, 10**6)
    mmin = Mm.min(axis=0)
    cnt = (Mm == mmin[None]).sum(axis=0)
    o = np.zeros_like(g)
    for k in range(len(pos)):
        win = (D[k] == dmin) & (Mm[k] == mmin) & (cnt == 1)
        o[win & (D[k] % 2 == 0)] = cols[k]
    return o


def f310(g):
    """Output = crop of the bbox of the color with the smallest bbox area."""
    best = None
    for c in range(10):
        m = g == c
        if not m.any():
            continue
        rs, cs = np.where(m)
        area = (rs.max()-rs.min()+1) * (cs.max()-cs.min()+1)
        if best is None or area < best[0]:
            best = (area, rs.min(), rs.max(), cs.min(), cs.max())
    _, r0, r1, c0, c1 = best
    return g[r0:r1+1, c0:c1+1]


def f377(g):
    """Nested rectangles: layer depth of a cell = min over the 4 axis rays of
    the number of color transitions to the grid edge. Output = (2L-1)^2 grid
    of concentric 1-px rings in layer colors (L = max depth + 1)."""
    def trans_l(x):
        t = np.zeros(x.shape, dtype=int); t[:, 1:] = x[:, 1:] != x[:, :-1]
        return np.cumsum(t, axis=1)
    dl = trans_l(g)
    dr = trans_l(g[:, ::-1])[:, ::-1]
    du = trans_l(g.T).T
    dd = trans_l(g.T[:, ::-1])[:, ::-1].T
    depth = np.minimum(np.minimum(dl, dr), np.minimum(du, dd))
    L = depth.max() + 1
    colors = [np.unique(g[depth == k])[0] for k in range(L)]
    n = 2*L - 1
    ii, jj = np.indices((n, n))
    ring = np.minimum(np.minimum(ii, jj), np.minimum(n-1-ii, n-1-jj))
    o = np.zeros((n, n), dtype=g.dtype)
    for k in range(L):
        o[ring == k] = colors[k]
    return o


def f358(g):
    """A vertical and a horizontal motif (contiguous colored runs) cross; extend
    each motif periodically (period = motif length) along its full line."""
    H, W = g.shape
    o = g.copy()
    colcounts = {c: (g[:, c] != 0).sum() for c in np.unique(np.argwhere(g != 0)[:, 1])}
    rowcounts = {r: (g[r] != 0).sum() for r in np.unique(np.argwhere(g != 0)[:, 0])}
    vc = max(colcounts, key=colcounts.get)
    rs = np.where(g[:, vc] != 0)[0]
    p = rs.max() - rs.min() + 1
    if p == len(rs):
        seq = g[rs.min():rs.max()+1, vc]
        for i in range(H):
            o[i, vc] = seq[(i - rs.min()) % p]
    hr = max(rowcounts, key=rowcounts.get)
    cs = np.where(g[hr] != 0)[0]
    p2 = cs.max() - cs.min() + 1
    if p2 == len(cs):
        seq2 = g[hr, cs.min():cs.max()+1]
        for j in range(W):
            o[hr, j] = seq2[(j - cs.min()) % p2]
    return o


def f280(g):
    """3-rectangles with a 2-marker on one edge: extend a (2t-1)-wide stripe
    (flanks 3, center line 2) from the marker away from the rectangle to the
    grid edge; t = contiguous 3-run length behind the marker + 1."""
    H, W = g.shape
    o = g.copy()
    for r, c in np.argwhere(g == 2):
        ext = None
        for dr, dc in ((-1,0),(1,0),(0,-1),(0,1)):
            rr, cc = r+dr, c+dc
            v = g[rr, cc] if 0 <= rr < H and 0 <= cc < W else 0
            if v == 0:
                ext = (dr, dc)
        dr, dc = ext
        t = 1; rr, cc = r-dr, c-dc
        while 0 <= rr < H and 0 <= cc < W and g[rr, cc] == 3:
            t += 1; rr -= dr; cc -= dc
        hw = t - 1
        rr, cc = r+dr, c+dc
        while 0 <= rr < H and 0 <= cc < W:
            o[rr, cc] = 2
            for k in range(1, hw+1):
                for s in (1, -1):
                    pr, pc = rr + s*k*dc, cc + s*k*dr
                    if 0 <= pr < H and 0 <= pc < W and g[pr, pc] == 0:
                        o[pr, pc] = 3
            rr += dr; cc += dc
    return o


def f281(g):
    """Bordered rectangle + single 8: stretch the rectangle along the axis
    toward the 8 so its far edge lands on the 8's row/col."""
    r8, c8 = np.argwhere(g == 8)[0]
    cols = [c for c in np.unique(g) if c not in (0, 8)]
    bb = {}
    for c in cols:
        rs, cs = np.where(g == c)
        bb[c] = (rs.min(), rs.max(), cs.min(), cs.max())
    a, b = cols
    contains = lambda x, y: x[0] <= y[0] and x[1] >= y[1] and x[2] <= y[2] and x[3] >= y[3]
    border, inner = (a, b) if contains(bb[a], bb[b]) else (b, a)
    r0, r1, c0, c1 = bb[border]
    if r8 > r1: r1 = r8
    elif r8 < r0: r0 = r8
    elif c8 > c1: c1 = c8
    elif c8 < c0: c0 = c8
    o = np.zeros_like(g)
    o[r0:r1+1, c0:c1+1] = inner
    o[r0, c0:c1+1] = border; o[r1, c0:c1+1] = border
    o[r0:r1+1, c0] = border; o[r0:r1+1, c1] = border
    return o


def f340(g):
    """Frame with 4 colored walls (corners 0): every interior dot teleports to
    the cell adjacent to the wall of its own color (same row/col); dots with
    no matching wall vanish."""
    H, W = g.shape
    top, bot, left, right = g[0,1], g[H-1,1], g[1,0], g[1,W-1]
    o = g.copy()
    inner = g[1:H-1, 1:W-1].copy()
    io = o[1:H-1, 1:W-1]
    io[:] = 0
    for r, c in np.argwhere(inner != 0):
        col = inner[r, c]
        if col == top: io[0, c] = col
        elif col == bot: io[-1, c] = col
        elif col == left: io[r, 0] = col
        elif col == right: io[r, -1] = col
    return o


def f324(g):
    """Two region colors in row/col bands; isolated intruder dots emit X
    diagonals. A painted cell takes mapping[underlying region color], where
    mapping = {underlying(dot): dot color}."""
    H, W = g.shape
    o = g.copy()
    vals = np.unique(g)
    iso = np.zeros(g.shape, dtype=bool)
    for c in vals:
        m = g == c
        pad = np.zeros((H+2, W+2), dtype=bool); pad[1:-1, 1:-1] = m
        nb = np.zeros(g.shape, dtype=int)
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if (dr, dc) != (0, 0):
                    nb += pad[1+dr:H+1+dr, 1+dc:W+1+dc]
        iso |= m & (nb == 0)
    counts = {c: int((g == c).sum()) for c in vals}
    regvals = sorted(counts, key=lambda c: -counts[c])[:2]
    def lines(c):
        ok = (g == c) | iso
        return (ok.all(axis=1) & (g == c).any(axis=1),
                ok.all(axis=0) & (g == c).any(axis=0))
    (rl0, cl0), (rl1, cl1) = lines(regvals[0]), lines(regvals[1])
    both0 = rl0.any() and cl0.any(); both1 = rl1.any() and cl1.any()
    if both0 != both1:
        L, B, rl, cl = (regvals[0], regvals[1], rl0, cl0) if both0 else \
                       (regvals[1], regvals[0], rl1, cl1)
        underlying = np.where(rl[:, None] | cl[None, :], L, B)
    elif cl0.any() or cl1.any():
        underlying = np.broadcast_to(np.where(cl0, regvals[0], regvals[1])[None, :], g.shape).copy()
    else:
        underlying = np.broadcast_to(np.where(rl0, regvals[0], regvals[1])[:, None], g.shape).copy()
    dots = [(r, c, g[r, c]) for r, c in np.argwhere(iso & (g != underlying))]
    mapping = {underlying[r, c]: col for r, c, col in dots}
    diag = np.zeros(g.shape, dtype=bool)
    for r, c, _ in dots:
        for dr, dc in ((1,1),(1,-1),(-1,1),(-1,-1)):
            rr, cc = r+dr, c+dc
            while 0 <= rr < H and 0 <= cc < W:
                diag[rr, cc] = True; rr += dr; cc += dc
    dotmask = np.zeros(g.shape, dtype=bool)
    for r, c, _ in dots:
        dotmask[r, c] = True
    for r, c in np.argwhere(diag & ~dotmask):
        v = underlying[r, c]
        if v in mapping:
            o[r, c] = mapping[v]
    return o


def f349(g):
    """9-blocks (rectangles): ring of 3 with thickness max(h,w)//2 around each;
    a width-of-block trail of 1s drops straight down starting after the ring.
    Precedence: 9 > 3 > 1."""
    H, W = g.shape
    _, comps = _components(g == 9, 4)
    trail = np.zeros(g.shape, dtype=bool); ring = np.zeros(g.shape, dtype=bool)
    for cells in comps.values():
        rs = [r for r, _ in cells]; cs = [c for _, c in cells]
        r0, r1, c0, c1 = min(rs), max(rs), min(cs), max(cs)
        t = max(r1-r0+1, c1-c0+1) // 2
        for r in range(max(0, r0-t), min(H, r1+t+1)):
            for c in range(max(0, c0-t), min(W, c1+t+1)):
                if not (r0 <= r <= r1 and c0 <= c <= c1):
                    ring[r, c] = True
        for r in range(r1+t+1, H):
            trail[r, c0:c1+1] = True
    o = np.zeros_like(g)
    o[trail] = 1; o[ring] = 3; o[g == 9] = 9
    return o


def f382(g):
    """8-dots on one border emit perpendicular stripes; each 2-marker on a
    perpendicular border shifts the stripe pattern by 1 away from the marker
    wall from that row/col onward. Markers stay."""
    H, W = g.shape
    pos8 = np.argwhere(g == 8); pos2 = np.argwhere(g == 2)
    def wall(pos):
        if (pos[:, 0] == 0).all(): return 'top'
        if (pos[:, 0] == H-1).all(): return 'bottom'
        if (pos[:, 1] == 0).all(): return 'left'
        if (pos[:, 1] == W-1).all(): return 'right'
    w8, w2 = wall(pos8), wall(pos2)
    o = np.zeros_like(g)
    if w8 in ('top', 'bottom'):
        pat = np.zeros(W, dtype=bool); pat[[c for _, c in pos8]] = True
        s = 1 if w2 == 'left' else -1
        marks = sorted(pos2[:, 0])
        for i in range(H):
            k = sum(1 for mr in marks if (mr <= i if w8 == 'top' else mr >= i))
            for c in np.where(pat)[0]:
                c2 = c + s*k
                if 0 <= c2 < W: o[i, c2] = 8
    else:
        pat = np.zeros(H, dtype=bool); pat[[r for r, _ in pos8]] = True
        s = 1 if w2 == 'top' else -1
        marks = sorted(pos2[:, 1])
        for j in range(W):
            k = sum(1 for mc in marks if (mc <= j if w8 == 'left' else mc >= j))
            for r in np.where(pat)[0]:
                r2 = r + s*k
                if 0 <= r2 < H: o[r2, j] = 8
    for r, c in pos2:
        o[r, c] = 2
    return o


def f313(g):
    """k-color brick/checker pattern p(i,j)=colors[res(i,j)] partially covered
    by junk (junk colors have same-color 4-adjacency; pattern colors never do).
    Output = full-grid pattern with phase +1. res is one of
    (j+i%2)%k, (i+j%2)%k, (i+j)%k, (i-j)%k."""
    adj = set()
    for c in np.unique(g):
        m = g == c
        if (m[:, 1:] & m[:, :-1]).any() or (m[1:] & m[:-1]).any():
            adj.add(int(c))
    patmask = ~np.isin(g, list(adj))
    k = len(np.unique(g[patmask]))
    ii, jj = np.indices(g.shape)
    for s in ((jj + ii % 2) % k, (ii + jj % 2) % k, (ii + jj) % k, (ii - jj) % k):
        maj = []
        for r in range(k):
            cells = g[(s == r) & patmask]
            u = np.unique(cells)
            if len(cells) == 0 or len(u) != 1:
                maj = None; break
            maj.append(u[0])
        if maj is not None:
            return np.array(maj)[(s + 1) % k]


def f379(g):
    """Full 8-lines; each 2-dot sends a 2-ray to the nearest line in each
    perpendicular direction; at every crossing stamp a 3x3 of 8 with center 2."""
    H, W = g.shape
    rowline = sorted(np.where((g == 8).all(axis=1))[0])
    colline = sorted(np.where((g == 8).all(axis=0))[0])
    o = g.copy(); blocks = []
    for r, c in np.argwhere(g == 2):
        if r in rowline or c in colline:
            continue
        up = [x for x in rowline if x < r]; dn = [x for x in rowline if x > r]
        lf = [x for x in colline if x < c]; rt = [x for x in colline if x > c]
        for lr in ([max(up)] if up else []) + ([min(dn)] if dn else []):
            step = 1 if lr > r else -1
            for rr in range(r+step, lr, step):
                o[rr, c] = 2
            blocks.append((lr, c))
        for lc in ([max(lf)] if lf else []) + ([min(rt)] if rt else []):
            step = 1 if lc > c else -1
            for cc in range(c+step, lc, step):
                o[r, cc] = 2
            blocks.append((r, lc))
    for br, bc in blocks:
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                rr, cc = br+dr, bc+dc
                if 0 <= rr < H and 0 <= cc < W:
                    o[rr, cc] = 2 if (dr, dc) == (0, 0) else 8
    return o


def f387(g):
    """Dot pairs (2 colors) at rectangle corners: 3x3 ring of the OTHER color
    around each dot (center keeps its color); on segments between aligned dots,
    5s at every cell whose min axis-distance to the two dots is even."""
    H, W = g.shape
    dots = np.argwhere(g != 0)
    o = g.copy()
    cset = sorted(set(int(g[r, c]) for r, c in dots))
    other = {cset[0]: cset[1], cset[1]: cset[0]}
    for r, c in dots:
        pc = other[int(g[r, c])]
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                rr, cc = r+dr, c+dc
                if 0 <= rr < H and 0 <= cc < W and (dr, dc) != (0, 0):
                    o[rr, cc] = pc
    dl = [tuple(d) for d in dots]
    for i in range(len(dl)):
        for j in range(i+1, len(dl)):
            (r1, c1), (r2, c2) = dl[i], dl[j]
            if r1 == r2 and abs(c1-c2) > 3:
                lo, hi = sorted((c1, c2))
                for c in range(lo+2, hi-1):
                    if min(c-lo, hi-c) % 2 == 0:
                        o[r1, c] = 5
            if c1 == c2 and abs(r1-r2) > 3:
                lo, hi = sorted((r1, r2))
                for r in range(lo+2, hi-1):
                    if min(r-lo, hi-r) % 2 == 0:
                        o[r, c1] = 5
    return o


def f390(g):
    """5-shapes reflect across the solid line (row/col with most 2s) of the
    nearest 2-bracket; original 5s erased."""
    H, W = g.shape
    o = g.copy(); o[g == 5] = 0
    _, comps = _components(g == 2, 8)
    from collections import Counter
    axes = []
    for cells in comps.values():
        rc = Counter(r for r, _ in cells); cc = Counter(c for _, c in cells)
        (rm, rn), (cm, cn) = rc.most_common(1)[0], cc.most_common(1)[0]
        axes.append(('r', rm) if rn >= cn else ('c', cm))
    for r, c in np.argwhere(g == 5):
        _, ax, p = min((abs(r-p) if ax == 'r' else abs(c-p), ax, p) for ax, p in axes)
        if ax == 'r': o[2*p - r, c] = 5
        else: o[r, 2*p - c] = 5
    return o


def f400_dummy():
    pass


def f275(g):
    """Input = two HxH halves along the long axis: an 8-stencil and a color
    grid. Output (H^2 x H^2) = Kronecker product kron(colors, stencil mask)."""
    H, W = g.shape
    A, B = (g[:, :H], g[:, H:]) if W == 2*H else (g[:W], g[W:])
    sten, colr = (A, B) if (A == 8).any() else (B, A)
    return np.kron(colr, (sten == 8).astype(g.dtype))


def f284(g):
    """Two axis-aligned dots distance d apart: each extends a ray toward the
    other for a=(d-3)//2 cells ending in a 5-cell C-cap (perpendicular +-2)
    plus stubs one step further at perpendicular +-2; caps interlock."""
    H, W = g.shape
    (r1, c1), (r2, c2) = np.argwhere(g != 0)
    A, B = int(g[r1, c1]), int(g[r2, c2])
    o = g.copy()
    def put(r, c, col):
        if 0 <= r < H and 0 <= c < W:
            o[r, c] = col
    if r1 == r2:
        if c1 > c2: (c1, c2), (A, B) = (c2, c1), (B, A)
        a = (c2 - c1 - 3) // 2
        for k in range(1, a+1):
            put(r1, c1+k, A); put(r1, c2-k, B)
        for d in (-2, -1, 0, 1, 2):
            put(r1+d, c1+a, A); put(r1+d, c2-a, B)
        for d in (-2, 2):
            put(r1+d, c1+a+1, A); put(r1+d, c2-a-1, B)
    else:
        if r1 > r2: (r1, r2), (A, B) = (r2, r1), (B, A)
        a = (r2 - r1 - 3) // 2
        for k in range(1, a+1):
            put(r1+k, c1, A); put(r2-k, c1, B)
        for d in (-2, -1, 0, 1, 2):
            put(r1+a, c1+d, A); put(r2-a, c1+d, B)
        for d in (-2, 2):
            put(r1+a+1, c1+d, A); put(r2-a-1, c1+d, B)
    return o


def f370(g):
    """Uniform background with a hole-motif (0-cells) and one marker dot
    diagonally adjacent to a hole. Let d = marker - that hole (diagonal unit),
    p = max k with marker - k*d in holes. Stamp the hole-motif at shifts
    m*p*d (m>=1) in the marker color, painting only background cells."""
    H, W = g.shape
    vals, counts = np.unique(g, return_counts=True)
    bg = vals[np.argmax(counts)]
    holes = set(map(tuple, np.argwhere(g == 0)))
    (mr, mc), = np.argwhere((g != bg) & (g != 0))
    mcol = g[mr, mc]
    d = next((dr, dc) for dr, dc in ((1,1),(1,-1),(-1,1),(-1,-1))
             if (mr-dr, mc-dc) in holes)
    p = max(k for k in range(1, 40) if (mr-k*d[0], mc-k*d[1]) in holes)
    o = g.copy()
    for m in range(1, 40):
        sh = m * p
        if not any(0 <= r+sh*d[0] < H and 0 <= c+sh*d[1] < W for r, c in holes):
            break
        for r, c in holes:
            rr, cc = r+sh*d[0], c+sh*d[1]
            if 0 <= rr < H and 0 <= cc < W and g[rr, cc] == bg:
                o[rr, cc] = mcol
    return o


def f383(g):
    """2-thick frame (color A = corner color of nonzero bbox) with interior
    color B; B-colored anomalies on the frame ring emit a perpendicular full
    line: A inside the bbox, B outside; anomaly repaired to A."""
    H, W = g.shape
    nz = np.argwhere(g != 0)
    r0, r1 = nz[:, 0].min(), nz[:, 0].max()
    c0, c1 = nz[:, 1].min(), nz[:, 1].max()
    A = g[r0, c0]
    B = [c for c in np.unique(g) if c not in (0, A)][0]
    ring = np.zeros(g.shape, dtype=bool)
    ring[r0:r1+1, c0:c1+1] = True
    ring[r0+2:r1-1, c0+2:c1-1] = False
    o = g.copy()
    for r, c in np.argwhere((g == B) & ring):
        if r <= r0+1 or r >= r1-1:
            o[r0:r1+1, c] = A; o[:r0, c] = B; o[r1+1:, c] = B
        else:
            o[r, c0:c1+1] = A; o[r, :c0] = B; o[r, c1+1:] = B
    return o


def f364(g):
    """3-colored snakes recolored by topology: branched (a deg-3 cell, i.e.
    3 endpoints) -> 2; simple path with 2 corners (U/S) -> 6; 1 corner (L) -> 1.
    (Verified: the two corners of a 2-corner path always differ in type.)"""
    H, W = g.shape
    o = g.copy()
    _, comps = _components(g == 3, 8)
    for cells in comps.values():
        cellset = set(cells)
        deg = {(r, c): sum((r+dr, c+dc) in cellset for dr, dc in ((1,0),(-1,0),(0,1),(0,-1)))
               for r, c in cells}
        ends = sum(1 for v in deg.values() if v == 1)
        corners = 0
        for r, c in cells:
            if deg[(r, c)] == 2:
                nbs = [(dr, dc) for dr, dc in ((1,0),(-1,0),(0,1),(0,-1))
                       if (r+dr, c+dc) in cellset]
                if abs(nbs[0][0]) != abs(nbs[1][0]):
                    corners += 1
        col = 2 if ends >= 3 else (6 if corners == 2 else 1)
        for r, c in cells:
            o[r, c] = col
    return o


RULES = {
    275: f275, 279: f279, 280: f280, 281: f281, 284: f284, 286: f286,
    287: f287, 303: f303, 306: f306, 310: f310, 312: f312, 313: f313,
    324: f324, 328: f328, 338: f338, 340: f340, 349: f349, 350: f350,
    358: f358, 364: f364, 367: f367, 370: f370, 377: f377, 379: f379,
    382: f382, 383: f383, 387: f387, 390: f390, 400: f400,
}


def main():
    allok = True
    for t in sorted(RULES):
        with open(ROOT / f"task{t:03d}.json") as f:
            d = json.load(f)
        bad = total = 0
        for k in ("train", "test", "arc-gen"):
            for ex in d[k]:
                total += 1
                gi = np.array(ex["input"]); go = np.array(ex["output"])
                try:
                    p = RULES[t](gi)
                except Exception:
                    p = None
                if p is None or p.shape != go.shape or not (p == go).all():
                    bad += 1
        status = "VERIFIED" if bad == 0 else f"FAILED {bad}/{total}"
        if bad:
            allok = False
        print(f"task{t:03d}: {status}")
    print("ALL VERIFIED" if allok else "SOME FAILED")


if __name__ == "__main__":
    main()
