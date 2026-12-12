"""Quick preview of Stage B: replay fact-steered SemStamp selection on Stage A pools.

Mirrors GroundedGenerator + generate_document: batches of `per_call` candidates target the
uncovered facts of a paragraph in turn; the first candidate with a valid LSH region that
passes the margin is accepted; after `cap` candidates the last usable candidate (or the
source sentence) is kept as a fallback. Uses the temperature-0.9 pool, drops candidates cut
at a decimal or abbreviation (Stage A bug), ignores the rare repeat/merge filters.
No attacks: this estimates detection of the saved document only.

    PYTHONPATH=src python scripts/preview_replay.py kaggle_output_pools/pools --keys 10
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

SEM_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SEM_ROOT / "src"))

from semwm.common.config import SemStampConfig  # noqa: E402
from semwm.common.stats import binomial_p_value  # noqa: E402
from semwm.rewrite.pools import load_pool  # noqa: E402
from semwm.semstamp import LSHPartition  # noqa: E402

CUT = re.compile(r"(\d\.|\b(e\.g|i\.e|etc|vs|al|approx|Fig|No)\.)$")


def replay(meta, cand, fact_emb, part, cap=100, per_call=16, temperature=0.9, min_sim=0.6):
    recs = meta["candidates"]
    states, mok = part.states(cand), part.margin_ok(cand)
    fstates = part.states(fact_emb)
    pools: dict[tuple[int, int], list[int]] = {}
    for i, r in enumerate(recs):
        if temperature is None or r["temperature"] == temperature:
            pools.setdefault((r["block"], r["fact"]), []).append(i)
    usable = np.array([bool(r["text"]) and not r["reasons"] and r.get("sim_fact", 0) >= min_sim
                       and not CUT.search(r["text"]) for r in recs])
    offset, row = {}, 0
    for j, fs in enumerate(meta["facts"]):
        for f in range(len(fs)):
            offset[(j, f)] = row
            row += 1
    prev, chain_valid, fallbacks, first = None, [], 0, True
    for j, fs in enumerate(meta["facts"]):
        rem = list(range(len(fs)))
        ptr = {f: 0 for f in rem}
        while rem:
            accepted, last, trial, call = None, None, 0, 0
            while trial < cap and accepted is None:
                f = rem[call % len(rem)]
                call += 1
                pool = pools.get((j, f), [])
                batch = pool[ptr[f]:ptr[f] + per_call]
                ptr[f] += per_call
                if not batch and all(ptr[g] >= len(pools.get((j, g), [])) for g in rem):
                    break
                for i in batch:
                    trial += 1
                    if usable[i]:
                        if first:
                            accepted = (f, int(states[i]))
                            break
                        last = (f, int(states[i]))
                        if mok[i] and states[i] in part.valid_states(prev):
                            accepted = (f, int(states[i]))
                            break
                    if trial >= cap:
                        break
            if accepted is None:
                fallbacks += 0 if first else 1
                accepted = last or (rem[0], int(fstates[offset[(j, rem[0])]]))
            f, st = accepted
            if not first:
                chain_valid.append(st in part.valid_states(prev))
            first = False
            prev = st
            rem.remove(f)
    return chain_valid, fallbacks


def source_chain(fact_emb, part):
    st = part.states(fact_emb)
    return [st[i] in part.valid_states(st[i - 1]) for i in range(1, len(st))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pools")
    ap.add_argument("--keys", type=int, default=10)
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument("--extra", action="store_true", help="also try other bits/lambda and cap 200 (all temperatures)")
    args = ap.parse_args()
    d = Path(args.pools)
    docs = [load_pool(d, p.name[:-len(".pool.json")]) for p in sorted(d.glob("*.pool.json"))]
    settings = [(3, 0.25, 0.02, 100), (3, 0.25, 0.01, 100), (3, 0.25, 0.005, 100), (3, 0.25, 0.0, 100),
                (3, 0.25, 0.01, 50), (3, 0.5, 0.02, 100), (3, 0.5, 0.01, 100)]
    if args.extra:
        settings = [(3, 0.25, 0.0, 100), (3, 0.5, 0.0, 100), (2, 0.5, 0.0, 100), (4, 0.25, 0.0, 100),
                    (3, 0.25, 0.0, 200), (3, 0.25, 0.01, 200), (3, 0.5, 0.005, 100)]
    print(f"{len(docs)} documents x {args.keys} keys per setting, alpha {args.alpha}\n")
    print("bits lambda margin cap | detected | valid share | fallback share | false positives on sources")
    for bits, lmbd, margin, cap in settings:
        det, vshare, fshare, fp = [], [], [], []
        for k in range(args.keys):
            part = LSHPartition(768, SemStampConfig(n_bits=bits, lmbd=lmbd, margin=margin, secret_key=f"preview-{k}"))
            p0 = len(part.valid_states(0)) / part.n_states
            for meta, cand, fact_emb in docs:
                v, fb = replay(meta, cand, fact_emb, part, cap=cap, temperature=None if cap > 128 else 0.9)
                det.append(binomial_p_value(sum(v), len(v), p0) <= args.alpha)
                vshare.append(np.mean(v))
                fshare.append(fb / len(v))
                s = source_chain(fact_emb, part)
                fp.append(binomial_p_value(sum(s), len(s), p0) <= args.alpha)
        print(f"{bits:>4} {lmbd:>6} {margin:>6} {cap:>3} | {np.mean(det):>7.0%} | {np.mean(vshare):>10.0%} | "
              f"{np.mean(fshare):>13.0%} | {np.mean(fp):.0%} of {len(fp)}")


if __name__ == "__main__":
    main()
