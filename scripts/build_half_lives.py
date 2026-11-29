"""Builds utils/spectrum_analysis/half_lives.json: half-life (seconds) for every
isotope key in data/nudat_gamma.json.

Sources, in order of preference:
  1. ICRP-107 decay data      (pip install radioactivedecay)
  2. NUBASE ground states      (pip install mendeleev)   - exotic short-lived nuclides
  3. "T1/2=...s" embedded in the NuDat isomer keys, e.g. "24Na[E=472.2keV;T1/2=0.0202s;...]"

For every isotope the decay-chain ANCESTORS (ICRP-107, branching >= 0.1 %, up to
8 generations) are stored too, plus the "supported" half-life = the longest
half-life among the isotope and its ancestors. A short-lived daughter in
equilibrium with a long-lived parent (214Bi <- 226Ra, 208Tl <- 228Th) is
supplied for as long as the parent lives, so that is the half-life that
matters when judging whether it can be present.

Only needed to regenerate the JSON; the analysis code just reads the JSON.
Usage:  python scripts/build_half_lives.py [--nudat data/nudat_gamma.json]
"""

import argparse
import json
import math
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = PROJECT_ROOT / "utils" / "spectrum_analysis" / "half_lives.json"

YEAR_S = 365.2422 * 86400.0
UNIT_S = {
    "ysec": 1e-24, "zsec": 1e-21, "asec": 1e-18, "fsec": 1e-15, "psec": 1e-12, "nsec": 1e-9,
    "usec": 1e-6, "msec": 1e-3, "sec": 1.0, "minute": 60.0, "hour": 3600.0, "day": 86400.0,
    "year": YEAR_S, "kyear": 1e3 * YEAR_S, "Myear": 1e6 * YEAR_S, "Gyear": 1e9 * YEAR_S,
    "Tyear": 1e12 * YEAR_S, "Pyear": 1e15 * YEAR_S, "Eyear": 1e18 * YEAR_S, "Zyear": 1e21 * YEAR_S,
    "Yyear": 1e24 * YEAR_S,
}
KEY_RE = re.compile(r"^(\d+)(m\d?)?([A-Z][a-z]?)$")
BRACKET_RE = re.compile(r"T1/2=([0-9.eE+-]+)\s*([A-Za-z]+)")
KEY_UNITS = {"s": 1.0, "ms": 1e-3, "us": 1e-6, "ns": 1e-9, "ps": 1e-12, "m": 60.0, "h": 3600.0,
             "d": 86400.0, "y": YEAR_S}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nudat", default=str(PROJECT_ROOT / "data" / "nudat_gamma.json"))
    args = parser.parse_args()

    import radioactivedecay as rd
    from mendeleev.fetch import fetch_table

    keys = list(json.load(open(args.nudat, encoding="utf-8")))
    icrp = set(rd.DEFAULTDATA.nuclides)
    iso = fetch_table("isotopes").merge(fetch_table("elements")[["atomic_number", "symbol"]], on="atomic_number")
    nubase = {}
    for _, r in iso.iterrows():
        if not r["is_radioactive"]:
            nubase[(r["symbol"], int(r["mass_number"]))] = math.inf
        elif r["half_life"] == r["half_life"] and r["half_life_unit"] in UNIT_S:
            nubase[(r["symbol"], int(r["mass_number"]))] = float(r["half_life"]) * UNIT_S[r["half_life_unit"]]

    # ---- half-lives + mapping nudat key -> ICRP name
    out, sources, to_rd = {}, {"ICRP-107": 0, "NUBASE": 0, "NuDat key": 0, "missing": 0}, {}
    for k in keys:
        base = k.split("[")[0]
        m = KEY_RE.match(base)
        a, meta, el = m.groups() if m else (None, None, None)
        b = BRACKET_RE.search(k)
        if b:  # isomer with its own T1/2 in the key
            t = float(b.group(1)) * KEY_UNITS.get(b.group(2).lower(), 1.0)
            out[k] = {"half_life_s": t, "source": "NuDat key"}
            sources["NuDat key"] += 1
            if m:  # map to the ICRP isomer with the closest half-life
                cands = [n for n in icrp if n.startswith(f"{el}-{a}") and n[len(f"{el}-{a}"):] in ("m", "n", "p")]
                best = min(cands, key=lambda n: abs(math.log(rd.Nuclide(n).half_life("s") / t)), default=None)
                if best and abs(math.log(rd.Nuclide(best).half_life("s") / t)) < 0.1:
                    to_rd[k] = best
            continue
        if not m:
            sources["missing"] += 1
            continue
        rd_name = f"{el}-{a}{meta or ''}"
        if rd_name in icrp:
            out[k] = {"half_life_s": float(rd.Nuclide(rd_name).half_life("s")), "source": "ICRP-107"}
            to_rd[k] = rd_name
            sources["ICRP-107"] += 1
        elif not meta and (el, int(a)) in nubase:
            out[k] = {"half_life_s": nubase[(el, int(a))], "source": "NUBASE"}
            sources["NUBASE"] += 1
        else:
            sources["missing"] += 1

    # ---- ancestors from the inverted ICRP progeny graph
    parents = {}
    for n in icrp:
        nuc = rd.Nuclide(n)
        for child, br in zip(nuc.progeny(), nuc.branching_fractions()):
            if br >= 1e-3:
                parents.setdefault(child, set()).add(n)
    from_rd = {}
    for k, n in to_rd.items():
        from_rd.setdefault(n, []).append(k)

    def ancestors(n, depth=8):
        seen, frontier = set(), {n}
        for _ in range(depth):
            frontier = {p for f in frontier for p in parents.get(f, ())} - seen - {n}
            if not frontier:
                break
            seen |= frontier
        return seen

    for k, n in to_rd.items():
        anc = ancestors(n)
        if not anc:
            continue
        anc_keys = sorted({kk for a_ in anc for kk in from_rd.get(a_, [])})
        longest = max(anc, key=lambda a_: rd.Nuclide(a_).half_life("s"))
        t_long = float(rd.Nuclide(longest).half_life("s"))
        out[k]["ancestors"] = anc_keys
        if t_long > out[k]["half_life_s"]:
            out[k]["supported_half_life_s"] = t_long
            out[k]["supported_by"] = from_rd.get(longest, [longest])[0]

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in sorted(out.items())}, f, indent=0, allow_nan=True)
    print(f"Wrote {len(out)} half-lives to {OUT_PATH}: {sources}")


if __name__ == "__main__":
    main()
