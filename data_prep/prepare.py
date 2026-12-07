# -*- coding: utf-8 -*-
"""Build the four benchmark datasets from their public sources.

Each dataset directory ``<out>/<Dataset>/`` receives four files::

    edges.csv             source,target           one directed trust arc per row
    preferences_full.csv  node,alternative,value  one expressed rating per row (raw scale)
    nodes.csv             node_id, source_node_id [, attributes]
    alternatives_full.csv alternative, source_alternative_id [, attributes], frequency, mean_observed

Protocol (the same for the four datasets):

  S1  one rating per (user, item): the latest evaluation wins where timestamps
      exist (Yelp); otherwise duplicates are averaged (FilmTrust, Ciao);
      LastFM has no duplicates.
  S2  node set = the users with at least one retained rating.
  S3  social graph from the native relations only: a directed trust link is
      kept as a single arc (FilmTrust, Ciao); a mutual friendship is stored as
      two arcs (LastFM, Yelp); self-loops are dropped.
  S4  largest strongly connected component of the trust graph (on a symmetric
      friendship graph this is the largest connected component).
  S5  nodes numbered by breadth-first search from the smallest source id
      (neighbours in ascending source-id order); alternatives numbered by
      descending frequency, source id ascending as the tie-break.
  S6  raw rating values; the normalization to [0, 1] happens at load time
      (mamm/data.py).
  S7  the four files and a summary of the counts.

Sources (download them yourself; none is redistributed with this repository):

  FilmTrust  Guo, Zhang and Thalmann (2013): ratings.txt, trust.txt
  Ciao       Tang, Gao and Liu (2012), ciao.zip: rating.mat, trustnetwork.mat
  LastFM     HetRec 2011: hetrec2011-lastfm-2k
  Yelp       Yelp Open Dataset (JSON): user, review and business files

Usage::

  python data_prep/prepare.py FilmTrust --src <dir with ratings.txt and trust.txt> --out data
  python data_prep/prepare.py Ciao     --src <dir with rating.mat and trustnetwork.mat> --out data
  python data_prep/prepare.py LastFM   --src <hetrec2011-lastfm-2k> --out data
  python data_prep/prepare.py Yelp     --src <yelp_dataset> --out data

Expected sizes (the paper's data table): FilmTrust 244 / 1,038 / 1,511 / 7,514,
LastFM 1,843 / 25,336 / 17,238 / 90,434, Ciao 6,535 / 109,766 / 102,730 /
269,681, Yelp 892,152 / 14,596,984 / 149,680 / 4,394,156 (nodes / arcs /
alternatives / ratings).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from array import array
from collections import Counter, defaultdict, deque

_T0 = time.time()


def log(msg):
    print(f"[{time.time() - _T0:8.1f}s] {msg}", flush=True)


def summary(out, n_nodes, n_arcs, n_alts, n_prefs, **extra):
    print("STATS", flush=True)
    print(f"N(nodes)={n_nodes}", flush=True)
    print(f"M(directed_edges)={n_arcs}", flush=True)
    print(f"L(alternatives)={n_alts}", flush=True)
    print(f"preference_rows={n_prefs}", flush=True)
    for k, v in extra.items():
        print(f"{k}={v}", flush=True)


# --------------------------------------------------------------------------
# shared stages for the two directed-trust benchmarks (FilmTrust, Ciao)
# --------------------------------------------------------------------------
def _largest_directed_scc(node_set, trust):
    """Largest strongly connected component (iterative Kosaraju)."""
    adj = defaultdict(list)
    radj = defaultdict(list)
    for a, b in trust:
        adj[a].append(b)
        radj[b].append(a)
    visited = set()
    finish = []
    for s in sorted(node_set):
        if s in visited:
            continue
        visited.add(s)
        stack = [(s, iter(adj.get(s, ())))]
        while stack:
            node, it = stack[-1]
            advanced = False
            for nxt in it:
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append((nxt, iter(adj.get(nxt, ()))))
                    advanced = True
                    break
            if not advanced:
                finish.append(node)
                stack.pop()
    visited2 = set()
    best = []
    for s in reversed(finish):
        if s in visited2:
            continue
        visited2.add(s)
        stack = [s]
        members = []
        while stack:
            x = stack.pop()
            members.append(x)
            for nxt in radj.get(x, ()):
                if nxt not in visited2:
                    visited2.add(nxt)
                    stack.append(nxt)
        if len(members) > len(best):
            best = members
    return sorted(best)


def _bfs_numbering(n_nodes, arcs):
    """node ids 0..n_nodes-1 by BFS from node 0, out-neighbours ascending."""
    adj_out = [[] for _ in range(n_nodes)]
    for a, b in arcs:
        adj_out[a].append(b)
    new_id = [-1] * n_nodes
    visited = [False] * n_nodes
    dq = deque([0])
    visited[0] = True
    cnt = 0
    while dq:
        u = dq.popleft()
        new_id[u] = cnt
        cnt += 1
        for v in sorted(adj_out[u]):
            if not visited[v]:
                visited[v] = True
                dq.append(v)
    assert cnt == n_nodes, "the component is not connected under BFS"
    return new_id


def _write_trust_benchmark(out, arcs, ratings, dropped_note):
    """Write the four files of FilmTrust / Ciao (shared S4-S7 stages)."""
    total_pref_users = len({u for u, _ in ratings})
    trust_users = {n for pair in arcs for n in pair}
    common = {u for u, _ in ratings} & trust_users
    trust = {(a, b) for a, b in arcs if a in common and b in common}
    log(f"trust: {len(arcs)} arcs after self-loop removal; common rating&trust users "
        f"{len(common)}; induced directed arcs: {len(trust)}")

    final_users = _largest_directed_scc({u for u, _ in ratings}, trust)
    node_set = set(final_users)
    arcs = sorted((a, b) for a, b in trust if a in node_set and b in node_set)
    ratings = {k: v for k, v in ratings.items() if k[0] in node_set}
    log(f"largest DIRECTED SCC: {len(final_users)} users, {len(arcs)} arcs "
        f"({total_pref_users - len(final_users)} users outside dropped)")

    n_nodes = len(final_users)
    rank_of_uid = {u: r for r, u in enumerate(final_users)}
    new_id_of_rank = _bfs_numbering(n_nodes, [(rank_of_uid[a], rank_of_uid[b]) for a, b in arcs])
    new_id_of_uid = {u: new_id_of_rank[rank_of_uid[u]] for u in final_users}
    log("node numbering: BFS from smallest source id (out-neighbours ascending)")

    freq = Counter(i for _, i in ratings)
    alts = sorted(freq, key=lambda i: (-freq[i], i))
    aid2id = {i: k for k, i in enumerate(alts)}
    os.makedirs(out, exist_ok=True)

    directed = sorted((new_id_of_uid[a], new_id_of_uid[b]) for a, b in arcs)
    with open(os.path.join(out, "edges.csv"), "w", encoding="utf-8", newline="") as f:
        f.write("source,target\n")
        f.write("".join(f"{s},{t}\n" for s, t in directed))
    log("edges.csv written")

    prefs = sorted((new_id_of_uid[u], aid2id[i], r) for (u, i), r in ratings.items())
    with open(os.path.join(out, "preferences_full.csv"), "w", encoding="utf-8", newline="") as f:
        f.write("node,alternative,value\n")
        for n, a, r in prefs:
            f.write(f"{n},{a},{r:g}\n")
    log(f"preferences_full.csv written: {len(prefs)} rows (raw ratings)")

    with open(os.path.join(out, "nodes.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["node_id", "source_node_id"])
        for u, nid in sorted(new_id_of_uid.items(), key=lambda kv: kv[1]):
            w.writerow([nid, u])
    log("nodes.csv written")

    stat = {}
    for (u, i), r in ratings.items():
        s, c = stat.get(i, (0.0, 0))
        stat[i] = (s + r, c + 1)
    with open(os.path.join(out, "alternatives_full.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["alternative", "source_alternative_id", "frequency", "mean_observed"])
        for k, i in enumerate(alts):
            s, c = stat[i]
            w.writerow([k, i, c, f"{s / c:.6f}"])
    log(f"alternatives_full.csv written: {len(alts)} rows")

    summary(out, n_nodes, len(arcs), len(alts), len(prefs), **dropped_note)


def prepare_filmtrust(src, out):
    """ratings.txt [user item rating(0.5..4)]; trust.txt [trustor trustee value],
    the trust links are directed."""
    grouped = defaultdict(list)
    with open(os.path.join(src, "ratings.txt"), encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 3:
                continue
            u, i, r = int(parts[0]), int(parts[1]), float(parts[2])
            grouped[(u, i)].append(r)
    dup_rows = sum(len(g) for g in grouped.values()) - len(grouped)
    ratings = {k: sum(g) / len(g) for k, g in grouped.items()}
    log(f"ratings: {len(ratings)} unique (user,item) pairs, duplicate rows averaged: {dup_rows}")

    arcs, rows, self_loops = [], 0, 0
    with open(os.path.join(src, "trust.txt"), encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 2:
                continue
            a, b = int(parts[0]), int(parts[1])
            rows += 1
            if a == b:
                self_loops += 1
                continue
            arcs.append((a, b))
    log(f"trust: {rows} raw rows, self-loops {self_loops}")
    _write_trust_benchmark(out, arcs, ratings, dict(duplicate_rating_rows=dup_rows))


def prepare_ciao(src, out):
    """rating.mat 'rating' [userid productid categoryid rating helpfulness];
    trustnetwork.mat 'trustnetwork' [trustor trustee] (directed)."""
    from scipy.io import loadmat
    mat = loadmat(os.path.join(src, "rating.mat"))["rating"]
    dropped_low = int((mat[:, 3] < 1).sum())
    log(f"rating matrix: {mat.shape[0]} rows, dropped rating<1 rows: {dropped_low} "
        f"-> {mat.shape[0] - dropped_low} retained raw rows")
    grouped = defaultdict(list)
    for row in mat:
        if float(row[3]) < 1:
            continue
        u, p, r = int(row[0]), int(row[1]), float(row[3])
        grouped[(u, p)].append(r)
    dup_rows = sum(len(g) for g in grouped.values()) - len(grouped)
    ratings = {k: sum(g) / len(g) for k, g in grouped.items()}
    log(f"ratings: {len(ratings)} unique (user,product) pairs, duplicate rows averaged: {dup_rows}")

    tr = loadmat(os.path.join(src, "trustnetwork.mat"))["trustnetwork"]
    arcs, rows, self_loops = [], 0, 0
    for pair in tr.tolist():
        a, b = int(pair[0]), int(pair[1])
        rows += 1
        if a == b:
            self_loops += 1
            continue
        arcs.append((a, b))
    log(f"trust: {rows} raw rows, self-loops {self_loops}")
    _write_trust_benchmark(out, arcs, ratings,
                           dict(dropped_rating_below_1=dropped_low, duplicate_rating_rows=dup_rows))


# --------------------------------------------------------------------------
# LastFM (HetRec 2011): mutual friendships, play counts
# --------------------------------------------------------------------------
def prepare_lastfm(src, out):
    def read_dat(name):
        with open(os.path.join(src, name), "r", encoding="utf-8", errors="replace") as f:
            header = f.readline().rstrip("\n").split("\t")
            for line in f:
                line = line.rstrip("\n")
                if line:
                    yield dict(zip(header, line.split("\t")))

    weights = {}
    user_ids = set()
    dup_pairs = 0
    for row in read_dat("user_artists.dat"):
        uid, aid, w = int(row["userID"]), int(row["artistID"]), int(row["weight"])
        user_ids.add(uid)
        if (uid, aid) in weights:
            dup_pairs += 1
        weights[(uid, aid)] = max(weights.get((uid, aid), -1), w)
    log(f"user_artists.dat: {len(weights)} pairs, {len(user_ids)} users, duplicate rows: {dup_pairs}")

    undirected = set()
    friend_rows = 0
    for row in read_dat("user_friends.dat"):
        a, b = int(row["userID"]), int(row["friendID"])
        friend_rows += 1
        if a != b:
            undirected.add((a, b) if a < b else (b, a))
    pairs = sorted(p for p in undirected if p[0] in user_ids and p[1] in user_ids)
    log(f"user_friends.dat: {friend_rows} rows -> {len(undirected)} undirected pairs, "
        f"{len(pairs)} induced on preference users")

    total_pref_users = len(user_ids)
    parent = {u: u for u in user_ids}

    def find(x):
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    comp = Counter(find(u) for u in user_ids)
    best_root, best_size = comp.most_common(1)[0]
    final_users = sorted(u for u in user_ids if find(u) == best_root)
    pairs = [p for p in pairs if p[0] in set(final_users)]
    weights = {k: v for k, v in weights.items() if k[0] in final_users}
    log(f"largest component: {best_size} users ({total_pref_users - best_size} dropped by SCC rule)")

    n_nodes = len(final_users)
    rank_of_uid = {u: r for r, u in enumerate(final_users)}
    adj = [[] for _ in range(n_nodes)]
    for a, b in pairs:
        ra, rb = rank_of_uid[a], rank_of_uid[b]
        adj[ra].append(rb)
        adj[rb].append(ra)
    new_id_of_rank = [-1] * n_nodes
    visited = [False] * n_nodes
    dq = deque([0])
    visited[0] = True
    cnt = 0
    while dq:
        u = dq.popleft()
        new_id_of_rank[u] = cnt
        cnt += 1
        for v in sorted(adj[u]):
            if not visited[v]:
                visited[v] = True
                dq.append(v)
    new_id_of_uid = {u: new_id_of_rank[rank_of_uid[u]] for u in final_users}
    log("node numbering: BFS from smallest source id (neighbours ascending)")

    freq = Counter()
    for (u, a) in weights:
        freq[a] += 1
    alts = sorted(freq, key=lambda a: (-freq[a], a))
    aid2id = {a: i for i, a in enumerate(alts)}
    os.makedirs(out, exist_ok=True)

    directed = []
    for a, b in pairs:
        directed.append((new_id_of_uid[a], new_id_of_uid[b]))
        directed.append((new_id_of_uid[b], new_id_of_uid[a]))
    directed.sort()
    with open(os.path.join(out, "edges.csv"), "w", encoding="utf-8", newline="") as f:
        f.write("source,target\n")
        f.write("".join(f"{s},{t}\n" for s, t in directed))
    log("edges.csv written")

    prefs = sorted((new_id_of_uid[u], aid2id[a], w) for (u, a), w in weights.items())
    with open(os.path.join(out, "preferences_full.csv"), "w", encoding="utf-8", newline="") as f:
        f.write("node,alternative,value\n")
        for n, a, w in prefs:
            f.write(f"{n},{a},{w}\n")
    log(f"preferences_full.csv written: {len(prefs)} rows")

    with open(os.path.join(out, "nodes.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["node_id", "source_node_id"])
        for u, nid in sorted(new_id_of_uid.items(), key=lambda kv: kv[1]):
            w.writerow([nid, u])
    log("nodes.csv written")

    artist_info = {}
    for row in read_dat("artists.dat"):
        artist_info[int(row["id"])] = (row["name"], row["url"])
    stat = {}
    for (u, a), w in weights.items():
        s, c = stat.get(a, (0, 0))
        stat[a] = (s + w, c + 1)
    with open(os.path.join(out, "alternatives_full.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["alternative", "source_alternative_id", "name", "url",
                    "frequency", "mean_observed"])
        for i, a in enumerate(alts):
            name, url = artist_info.get(a, ("", ""))
            s, c = stat[a]
            w.writerow([i, a, name, url, c, f"{s / c:.6f}"])
    log(f"alternatives_full.csv written: {len(alts)} rows")

    summary(out, n_nodes, len(directed), len(alts), len(prefs),
            density=f"{len(prefs) / (n_nodes * len(alts)):.6f}",
            dropped_users_outside_largest_cc=total_pref_users - best_size)


# --------------------------------------------------------------------------
# Yelp Open Dataset: mutual friendships, star ratings
# --------------------------------------------------------------------------
def prepare_yelp(src, out):
    user_f = os.path.join(src, "yelp_academic_dataset_user.json")
    rev_f = os.path.join(src, "yelp_academic_dataset_review.json")
    biz_f = os.path.join(src, "yelp_academic_dataset_business.json")

    # pass 1: an integer for every user_id (file order)
    uid_map, uid_list = {}, []
    pat = re.compile(r'"user_id":"([^"]+)"')
    with open(user_f, "r", encoding="utf-8") as f:
        for line in f:
            m = pat.search(line[:200])
            if m:
                s = m.group(1)
                if s not in uid_map:
                    uid_map[s] = len(uid_list)
                    uid_list.append(s)
    log(f"pass1 done: {len(uid_list)} user records")

    # pass 2: the latest review per (user, business)
    prefs = {}            # (uid<<32|bid) -> date_int*8 + (stars-1)
    biz_map, biz_list = {}, []
    review_users = set()
    total_reviews = dup_cells = missing_users = 0
    with open(rev_f, "r", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            total_reviews += 1
            u = uid_map.get(o["user_id"])
            if u is None:
                missing_users += 1
                continue
            b = o["business_id"]
            bi = biz_map.get(b)
            if bi is None:
                bi = len(biz_list)
                biz_map[b] = bi
                biz_list.append(b)
            d = o["date"]    # "YYYY-MM-DD HH:MM:SS"
            di = int(d[0:4] + d[5:7] + d[8:10] + d[11:13] + d[14:16] + d[17:19])
            packed = di * 8 + (int(o["stars"]) - 1)
            key = (u << 32) | bi
            cur = prefs.get(key)
            if cur is None:
                prefs[key] = packed
                review_users.add(u)
            else:
                dup_cells += 1
                if packed > cur:    # newer date wins; same-second ties keep the higher stars
                    prefs[key] = packed
            if total_reviews % 1_000_000 == 0:
                log(f"pass2: {total_reviews} reviews scanned, {len(prefs)} cells kept")
    log(f"pass2 done: {total_reviews} reviews -> {len(prefs)} unique (user,business) cells "
        f"({dup_cells} superseded, {missing_users} reviews with unknown user)")

    # pass 3: friendships among the review users
    import numpy as np
    keys = array("q")
    scanned_users = unknown_friend_tokens = 0
    with open(user_f, "r", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            u = uid_map.get(o["user_id"])
            if u is None or u not in review_users:
                continue
            scanned_users += 1
            fr = o.get("friends") or ""
            if not fr or fr == "None":
                continue
            for tok in fr.split(","):
                g = uid_map.get(tok.strip())
                if g is None:
                    unknown_friend_tokens += 1
                    continue
                if g in review_users and g != u:
                    keys.append((u << 32) | g if u < g else (g << 32) | u)
    uniq = np.unique(np.frombuffer(keys, dtype=np.int64))
    del keys
    fa = (uniq >> 32).astype(np.int64)
    fb = (uniq & 0xFFFFFFFF).astype(np.int64)
    del uniq
    log(f"pass3 done: {len(fa)} unique undirected friend pairs among review users "
        f"({unknown_friend_tokens} unknown tokens skipped)")

    # largest connected component (friendship is symmetric, so SCC == CC)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n_all = len(uid_list)
    g = coo_matrix((np.ones(len(fa), dtype=np.int8), (fa, fb)), shape=(n_all, n_all))
    n_comp, labels = connected_components(g, directed=False, connection="weak")
    sizes = np.bincount(labels, minlength=n_comp)
    best = int(sizes.argmax())
    in_cc = labels == best
    keep_e = in_cc[fa] & in_cc[fb]
    fa = fa[keep_e]
    fb = fb[keep_e]
    del g
    log(f"connected components: {n_comp}; largest has {int(sizes[best])} users "
        f"({len(review_users) - int(in_cc[list(review_users)].sum())} review users outside dropped)")

    # node numbering: rank = ascending source user id, then BFS from the smallest
    retained_uids = sorted((u for u in review_users if in_cc[u]), key=lambda i: uid_list[i])
    n_nodes = len(retained_uids)
    rank_of_uid = np.full(len(uid_list), -1, dtype=np.int64)
    for r, u in enumerate(retained_uids):
        rank_of_uid[u] = r
    fa_r = rank_of_uid[fa]
    fb_r = rank_of_uid[fb]
    src2 = np.concatenate([fa_r, fb_r])
    tgt2 = np.concatenate([fb_r, fa_r])
    order2 = np.lexsort((tgt2, src2))
    s_sorted = src2[order2]
    t_sorted = tgt2[order2]
    indptr = np.searchsorted(s_sorted, np.arange(n_nodes + 1))
    visited = np.zeros(n_nodes, dtype=bool)
    new_id_of_rank = np.full(n_nodes, -1, dtype=np.int64)
    dq = deque([0])
    visited[0] = True
    cnt = 0
    while dq:
        u = dq.popleft()
        new_id_of_rank[u] = cnt
        cnt += 1
        for v in t_sorted[indptr[u]:indptr[u + 1]].tolist():
            if not visited[v]:
                visited[v] = True
                dq.append(v)
    assert cnt == n_nodes
    new_id_of_uid = np.full(len(uid_list), -1, dtype=np.int64)
    new_id_of_uid[np.asarray(retained_uids, dtype=np.int64)] = new_id_of_rank
    del src2, tgt2, order2, s_sorted, t_sorted, indptr
    log(f"node numbering: BFS from smallest source id over {n_nodes} nodes")

    # directed arcs, both directions, sorted by (source, target)
    src_final = new_id_of_uid[fa]
    tgt_final = new_id_of_uid[fb]
    del fa, fb
    dir_keys = np.concatenate([(src_final << 32) | tgt_final,
                               (tgt_final << 32) | src_final])
    del src_final, tgt_final
    dir_keys.sort()
    n_edges = len(dir_keys)
    log(f"edges renumbered: {n_edges} directed rows over {n_nodes} nodes")

    # alternatives: contiguous ids, descending frequency, source id ascending as tie-break
    prefs_keys = np.fromiter(prefs.keys(), dtype=np.int64, count=len(prefs))
    packed_vals = np.fromiter(prefs.values(), dtype=np.int64, count=len(prefs))
    keep_p = in_cc[(prefs_keys >> 32).astype(np.int64)]
    prefs_keys = prefs_keys[keep_p]
    packed_vals = packed_vals[keep_p]
    biz_of_key = (prefs_keys & 0xFFFFFFFF).astype(np.int64)
    biz_counts = np.bincount(biz_of_key, minlength=len(biz_list))
    n_prefs = len(prefs_keys)
    alt_order = sorted(range(len(biz_list)), key=lambda i: (-int(biz_counts[i]), biz_list[i]))
    final_of_biz = np.empty(len(biz_list), dtype=np.int64)
    for new_id, bi in enumerate(alt_order):
        final_of_biz[bi] = new_id
    n_alts = len(biz_list)

    node_final = new_id_of_uid[(prefs_keys >> 32).astype(np.int64)]
    alt_final = final_of_biz[biz_of_key]
    row_keys = (node_final << 32) | alt_final
    order = np.argsort(row_keys, kind="stable")
    node_final = node_final[order]
    alt_final = alt_final[order]
    packed_vals = packed_vals[order]
    biz_of_key = biz_of_key[order]
    del prefs, prefs_keys, row_keys, order
    log("preference rows sorted")

    def write_csv_chunked(path, header, a, b, c=None, c_fmt=None):
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(header)
            step = 1_000_000
            for i in range(0, len(a), step):
                sa = a[i:i + step].tolist()
                sb = b[i:i + step].tolist()
                if c is None:
                    f.write("\n".join(f"{x},{y}" for x, y in zip(sa, sb)) + "\n")
                else:
                    sc = [c_fmt(v) for v in c[i:i + step].tolist()]
                    f.write("\n".join(f"{x},{y},{z}" for x, y, z in zip(sa, sb, sc)) + "\n")

    os.makedirs(out, exist_ok=True)
    src_out = (dir_keys >> 32).astype(np.int64)
    tgt_out = (dir_keys & 0xFFFFFFFF).astype(np.int64)
    write_csv_chunked(os.path.join(out, "edges.csv"), "source,target\n", src_out, tgt_out)
    log("edges.csv written")

    # raw stars are stored (packed value: date*8 + stars-1)
    write_csv_chunked(os.path.join(out, "preferences_full.csv"), "node,alternative,value\n",
                      node_final, alt_final, packed_vals,
                      lambda p: str(int(p) % 8 + 1))
    log(f"preferences_full.csv written: {n_prefs} rows (raw stars 1-5)")

    # nodes.csv: node_id <-> source user id, with the user attributes
    retained_set = set(retained_uids)
    log("pass4: collecting user attributes from user.json ...")
    user_attrs = {}
    with open(user_f, "r", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            u = uid_map.get(o["user_id"])
            if u is not None and u in retained_set:
                user_attrs[u] = (o.get("name", ""), o.get("review_count", ""),
                                 o.get("yelping_since", ""), o.get("average_stars", ""))
            if len(user_attrs) == n_nodes:
                break
    del retained_set
    with open(os.path.join(out, "nodes.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["node_id", "source_node_id", "name", "review_count", "yelping_since",
                    "average_stars"])
        for r, u in enumerate(retained_uids):
            name, rc, ys, ast = user_attrs.get(u, ("", "", "", ""))
            w.writerow([r, uid_list[u], name, rc, ys, ast])
    log(f"nodes.csv written ({len(user_attrs)} users with attributes)")

    # alternatives_full.csv: business attributes
    stars_row = packed_vals % 8 + 1
    star_sums = np.bincount(biz_of_key, weights=stars_row.astype(np.float64),
                            minlength=len(biz_list))
    log("pass5: collecting business attributes from business.json ...")
    biz_attrs = {}
    with open(biz_f, "r", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            bi = biz_map.get(o["business_id"])
            if bi is not None:
                cats = o.get("categories")
                if isinstance(cats, list):
                    cats = "; ".join(str(c) for c in cats)
                elif cats is None:
                    cats = ""
                biz_attrs[bi] = (o.get("name", ""), o.get("city", ""), cats)
    with open(os.path.join(out, "alternatives_full.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["alternative", "source_alternative_id", "name", "city", "categories",
                    "frequency", "mean_observed"])
        for i, bi in enumerate(alt_order):
            name, city, cats = biz_attrs.get(bi, ("", "", ""))
            c = int(biz_counts[bi])
            mean = star_sums[bi] / c if c else 0.0
            w.writerow([i, biz_list[bi], name, city, cats, c, f"{mean:.6f}"])
    log(f"alternatives_full.csv written: {len(alt_order)} rows")

    summary(out, n_nodes, n_edges, n_alts, n_prefs,
            total_user_records=len(uid_list), total_reviews=total_reviews,
            dedup_cells_rule3=dup_cells, reviews_missing_user=missing_users,
            density=f"{n_prefs / (n_nodes * n_alts):.8f}")


PREPARE = {"FilmTrust": prepare_filmtrust, "Ciao": prepare_ciao,
           "LastFM": prepare_lastfm, "Yelp": prepare_yelp}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dataset", choices=sorted(PREPARE))
    ap.add_argument("--src", required=True, help="directory of the raw files")
    ap.add_argument("--out", default=os.path.join("data"),
                    help="data root; files go to <out>/<dataset>/")
    args = ap.parse_args()
    if not os.path.isdir(args.src):
        sys.exit(f"{args.src} is not a directory")
    PREPARE[args.dataset](args.src, os.path.join(args.out, args.dataset))


if __name__ == "__main__":
    main()
