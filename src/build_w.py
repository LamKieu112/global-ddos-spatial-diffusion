"""Task 1: build W1 (geographic contiguity) and W2 (conflict/alliance network) for country sets A, B, C.
Run:    python build_w.py [folder]
Import: from build_w import build_all, placebo_w2, w2_minus_w1
Needs:  pip install geopandas libpysal networkx pyarrow"""
import sys
import warnings
from pathlib import Path
from urllib.request import urlretrieve

import geopandas as gpd
import networkx as nx
import pandas as pd
from libpysal import weights as lw
from shapely import union_all

DIR = Path(sys.argv[1]) if __name__ == "__main__" and len(sys.argv) > 1 else Path(r"C:\Users\lelam\Downloads\ddos_area")
NE_URL = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_10m_admin_0_countries.geojson"
# Mainland boxes (xmin, ymin, xmax, ymax): drop overseas parts that create fake neighbours.
# FR: Guyane touches BR and SR (box includes Corsica). ES: Ceuta and Melilla touch MA, Canaries dropped (box includes Balearics).
# Set METRO_ONLY = False to keep every part.
METRO_ONLY = True
METRO_BOX = {"FR": (-6, 41, 10, 52), "ES": (-10, 36.2, 5, 44)}
PAIRS_FILE = "w2_pairs_v1.csv"  # frozen W2 definition; main matrix = rows with in_main == 1
W1_EXCLUDE = {"UM"}  # US Minor Outlying Islands: one "country" spread over lon -177 to 167, so contiguity/KNN neighbours mean nothing
warnings.filterwarnings("ignore", message="The weights matrix is not fully connected")


def load_map():
    f = DIR / "ne_10m_admin_0_countries.geojson"
    if not f.exists():
        urlretrieve(NE_URL, f)
    g = gpd.read_file(f)[["ISO_A2_EH", "geometry"]].rename(columns={"ISO_A2_EH": "country"})
    g = g[g["country"] != "-99"]
    g["area"] = g.geometry.to_crs("EPSG:8857").area
    # a few small disputed/leased parts reuse a country code (e.g. Baykonur with KZ): keep the biggest part per code
    g = g.sort_values("area", ascending=False).drop_duplicates("country").sort_values("country").reset_index(drop=True)
    if METRO_ONLY:
        for iso, (x0, y0, x1, y1) in METRO_BOX.items():
            parts = g[g["country"] == iso].explode(index_parts=False)
            pts = parts.geometry.representative_point()
            keep = parts[pts.x.between(x0, x1) & pts.y.between(y0, y1)]
            g.loc[g["country"] == iso, "geometry"] = [union_all(keep.geometry.values)]
    return g


def country_sets():
    p = pd.read_parquet(DIR / "balanced_ddos_panel_v2.parquet", columns=["country", "full_cov", "big_half"]).drop_duplicates("country")
    return {"A": sorted(p["country"].tolist()), "B": sorted(p.loc[p["big_half"], "country"].tolist()), "C": sorted(p.loc[p["full_cov"], "country"].tolist())}


def attach_islands_k(w, knn):
    """libpysal.attach_islands only uses the FIRST neighbour of knn (it expects k=1), so passing k=3 still gives 1 link.
    This version links each island to all k neighbours of knn, symmetrically."""
    nbrs = {i: set(v) for i, v in w.neighbors.items()}
    for i in w.islands:
        for j in knn.neighbors[i]:
            nbrs[i].add(j)
            nbrs[j].add(i)
    return lw.W({i: sorted(v) for i, v in nbrs.items()}, id_order=w.id_order, silence_warnings=True)


def build_w1(g, codes):
    ids = sorted((set(codes) & set(g["country"])) - W1_EXCLUDE)
    sub = g[g["country"].isin(ids)].sort_values("country").reset_index(drop=True)
    w = lw.Queen.from_dataframe(sub, ids=ids, silence_warnings=True)
    n_isl = len(w.islands)
    if n_isl:
        knn = lw.KNN.from_dataframe(sub.to_crs("EPSG:8857"), k=3, ids=ids)  # equal-area projection for centroids
        w = attach_islands_k(w, knn)
    w.transform = "r"
    return w, ids, n_isl, sorted(set(codes) - set(ids))


def build_w2(codes, pairs):
    s = set(codes)
    nb = {}
    for a, b in zip(pairs["a"], pairs["b"]):
        if a in s and b in s and a != b:
            nb.setdefault(a, set()).add(b)
            nb.setdefault(b, set()).add(a)
    ids = sorted(nb)  # nodes with no edge are left out: W2 is defined on the connected nodes only
    w = lw.W({k: sorted(nb[k]) for k in ids}, id_order=ids, silence_warnings=True)
    w.transform = "r"
    return w, ids


def w2_minus_w1(w2, w1):
    """W2 without the edges that W1 already has (W2'). Nodes left with no edge are dropped."""
    nb = {}
    for i, nbs in w2.neighbors.items():
        for j in nbs:
            if j not in w1.neighbors.get(i, []):
                nb.setdefault(i, set()).add(j)
    ids = sorted(nb)
    w = lw.W({k: sorted(nb[k]) for k in ids}, id_order=ids, silence_warnings=True)
    w.transform = "r"
    return w, ids


def placebo_w2(w2, seed):
    """Same nodes and same degree of every node as w2, but random partners."""
    G = nx.Graph([(i, j) for i, nbs in w2.neighbors.items() for j in nbs])
    m = G.number_of_edges()
    nx.double_edge_swap(G, nswap=10 * m, max_tries=1000 * m, seed=seed)
    w = lw.W({n: sorted(G[n]) for n in w2.id_order}, id_order=list(w2.id_order), silence_warnings=True)
    w.transform = "r"
    return w


def build_all(exclude=()):
    """exclude: country codes to drop from every set (e.g. the top5 run: exclude=["US", "CN", "MY", "IL", "CA"])."""
    g, sets = load_map(), country_sets()
    pairs = pd.read_csv(DIR / PAIRS_FILE, keep_default_na=False)
    main = pairs[pairs["in_main"] == 1]
    out = {}
    for name, codes in sets.items():
        codes = [c for c in codes if c not in set(exclude)]
        w1, ids1, n_isl, dropped = build_w1(g, codes)
        w2, ids2 = build_w2(codes, main)
        out[name] = {"W1": (w1, ids1), "W2": (w2, ids2), "islands": n_isl, "no_polygon": dropped}
    return out, pairs  # pairs = all rows (main and supplementary)


if __name__ == "__main__":
    out, pairs = build_all()
    for name, d in out.items():
        w1, ids1 = d["W1"]
        w2, ids2 = d["W2"]
        print(f"[{name}] W1: {w1.n} nước | {w1.mean_neighbors:.2f} láng giềng TB | {d['islands']} nước đảo nối bằng KNN k=3 | không có polygon hoặc bị loại khỏi W1: {d['no_polygon']}")
        print(f"[{name}] W2: {w2.n} nước | {sum(w2.cardinalities.values()) // 2} cạnh")
        w2p, ids2p = w2_minus_w1(w2, w1)
        print(f"[{name}] W2 trùng W1: {sum(w2.cardinalities.values()) // 2 - sum(w2p.cardinalities.values()) // 2} cạnh | W2' (bỏ cạnh trùng): {w2p.n} nước, {sum(w2p.cardinalities.values()) // 2} cạnh")
        print(f"[{name}] bậc W2 lớn nhất:", dict(sorted(w2.cardinalities.items(), key=lambda kv: -kv[1])[:5]))
    A1, A2 = out["A"]["W1"][0], out["A"]["W2"][0]
    for c in ["DE", "SG", "NA", "FR", "ES", "US", "UM"]:
        print(c, "W1:", sorted(A1.neighbors[c]) if c in A1.neighbors else "không có trong W1")
    sa = set(country_sets()["A"])
    print("AO trong panel:", "AO" in sa, "| BW trong panel:", "BW" in sa)
    nodes = set(pairs["a"]) | set(pairs["b"])
    print(f"nước trong {PAIRS_FILE} nhưng không có trong tập A:", sorted(nodes - set(country_sets()["A"])))
    print("nước trong W2 (tập A):", out["A"]["W2"][1])