"""Full English ConceptNet as a CoNSA semantic network.

The small knowledge in ``consa.robotics.mini_kb`` covers only the words of the examples. For your
own requests, build the English part of ConceptNet 5.7 once (about 3.4 million edges between
about 1.1 million concepts) and load it in a second:

    python -m consa conceptnet                 # download (about 480 MB) and build, once
    python -m consa conceptnet --from file.gz  # build from a file you already downloaded

    from consa.representation.semantic.conceptnet import load_conceptnet
    net = load_conceptnet()                    # a CSRSemanticNetwork

ConceptNet 5.7 (Speer, Chin and Havasi, 2017) is licensed CC BY-SA 4.0; the built file is a
derived work under the same licence, so it is made on your computer and never stored in the
repository. Building needs numpy and about 3 GB of free memory.
"""
from __future__ import annotations

import gzip
import json
import os
import pickle
import sys
import urllib.request
from array import array

from consa.representation.semantic.semantic_network import REL_ID, CSRSemanticNetwork

URL = "https://s3.amazonaws.com/conceptnet/downloads/2019/edges/conceptnet-assertions-5.7.0.csv.gz"
HOME = os.path.join(os.path.expanduser("~"), ".consa")
DEFAULT = os.path.join(HOME, "conceptnet_en.pkl")
# Relations that say nothing about what an object is for, or say the opposite (Antonym,
# DistinctFrom), or are about word forms and etymology: left out of the robot's knowledge.
SKIP = ("ExternalURL", "Antonym", "DistinctFrom", "NotDesires", "NotCapableOf", "NotHasProperty", "NotUsedFor",
        "FormOf", "DerivedFrom", "EtymologicallyRelatedTo", "EtymologicallyDerivedFrom", "Synonym", "SimilarTo",
        "ObstructedBy", "dbpedia")


def _concept(uri: str) -> str | None:
    p = uri.split("/")                     # /c/en/coffee_cup/n -> coffee_cup
    return p[3] if len(p) > 3 and p[2] == "en" else None


def build(src: str, dst: str = DEFAULT, every: int = 5_000_000) -> str:
    """Keep edges between two English concepts (parts of speech merged), store them in both
    directions in compressed sparse-row form, and write the pickle that CSRSemanticNetwork reads."""
    import numpy as np
    names: list[str] = []
    idx: dict[str, int] = {}
    heads, tails, rels, ws = array("i"), array("i"), array("b"), array("f")

    def nid(c):
        i = idx.get(c)
        if i is None:
            i = idx[c] = len(names)
            names.append(c)
        return i

    with gzip.open(src, "rt", encoding="utf-8") as f:
        for n, line in enumerate(f):
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 5 or not (parts[2].startswith("/c/en/") and parts[3].startswith("/c/en/")):
                continue
            r = parts[1].split("/")[2]
            if r.startswith("dbpedia") or r in SKIP:
                continue
            a, b = _concept(parts[2]), _concept(parts[3])
            if not a or not b or a == b:
                continue
            try:
                w = float(json.loads(parts[4]).get("weight", 1.0))
            except ValueError:
                w = 1.0
            heads.append(nid(a)); tails.append(nid(b)); rels.append(REL_ID.get(r, REL_ID["Other"])); ws.append(w)
            if every and n % every == 0 and n:
                print(f"  {n:,} lines read, {len(heads):,} English edges", flush=True)
    h = np.concatenate([np.frombuffer(heads, np.int32), np.frombuffer(tails, np.int32)])
    t = np.concatenate([np.frombuffer(tails, np.int32), np.frombuffer(heads, np.int32)])
    r = np.concatenate([np.frombuffer(rels, np.int8)] * 2)
    w = np.concatenate([np.frombuffer(ws, np.float32)] * 2)
    order = np.argsort(h, kind="stable")
    indptr = np.zeros(len(names) + 1, np.int64)
    np.add.at(indptr, h + 1, 1)
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    with open(dst, "wb") as f:
        pickle.dump(dict(names=names, indptr=np.cumsum(indptr), nbr=t[order], rel=r[order], w=w[order]), f, protocol=4)
    print(f"{len(names):,} concepts, {len(heads):,} edges -> {dst}")
    return dst


def download(dst_gz: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(dst_gz)), exist_ok=True)
    print(f"downloading {URL}\n  to {dst_gz} (about 480 MB) ...", flush=True)
    tmp = dst_gz + ".part"
    with urllib.request.urlopen(URL, timeout=120) as r, open(tmp, "wb") as f:
        total, got = int(r.headers.get("Content-Length", 0)), 0
        while chunk := r.read(1 << 22):
            f.write(chunk)
            got += len(chunk)
            if total:
                print(f"\r  {100 * got / total:5.1f}%", end="", flush=True)
    os.replace(tmp, dst_gz)
    print()
    return dst_gz


def load_conceptnet(path: str = DEFAULT, hops: int = 3) -> CSRSemanticNetwork:
    """The English ConceptNet built by ``python -m consa conceptnet``. hops=3 lets a word reach an
    object through two intermediate concepts when no shorter path exists."""
    if not os.path.exists(path):
        from consa.errors import ConsaError
        raise ConsaError(f"{path} does not exist yet. Build it once with:  python -m consa conceptnet")
    net = CSRSemanticNetwork(path)
    net.hops = hops
    return net


def main(argv: list[str]) -> int:
    src = argv[argv.index("--from") + 1] if "--from" in argv else None
    dst = argv[argv.index("--out") + 1] if "--out" in argv else DEFAULT
    if os.path.exists(dst) and "--force" not in argv:
        print(f"{dst} already exists (use --force to build it again)")
        return 0
    if src is None:
        src = os.path.join(HOME, os.path.basename(URL))
        if not os.path.exists(src):
            download(src)
    build(src, dst)
    print("ConceptNet 5.7 (CC BY-SA 4.0), conceptnet.io. Load it with:\n"
          "  from consa.representation.semantic.conceptnet import load_conceptnet")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
