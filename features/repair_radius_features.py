#!/usr/bin/env python
"""
================================================================================
 repair_radius_features.py  —  B-site radius columns, create or augment
================================================================================

Repairs / adds these four columns

    B_site_ionic_radius
    B_site_radius_CN_used
    Goldschmidt_tolerance_factor
    Octahedral_factor

and these three provenance columns

    B_site_radius_operation
    B_site_radius_cn_status
    B_site_radius_ox_extrapolated_flag

TWO MODES — CHOSEN AUTOMATICALLY FROM WHETHER --output EXISTS
------------------------------------------------------------

  CREATE   --output does not exist yet
           Reads --input, computes the columns, writes a new --output.

  AUGMENT  --output already exists
           Reads the EXISTING --output and treats it as the working table:
           the columns above are written into it, and EVERY OTHER COLUMN
           ALREADY IN THAT FILE IS LEFT UNTOUCHED.  New columns are appended
           at the end, so existing column order never changes.

Why augment matters here: file 2 accumulates columns from several scripts
(Script 3's DOS descriptors, the structure/geometry block, and so on).  The
previous version always rebuilt the table from --input, so re-running it
after those scripts would have silently dropped their columns.  In augment
mode the existing file is the base and nothing outside the seven columns
listed above is rewritten.

Anything the existing file is missing but this script needs
(`B_site`, `B_site_oxidation_state`, `A_site_ionic_radius`) is pulled in from
--input, aligned on `material_id` (falling back to `formula`, then to row
order if neither is usable and the row counts match).

Row count is never changed, in either mode.

SCIENCE — UNCHANGED FROM THE PREVIOUS VERSION
---------------------------------------------

Works off the columns Script 1 already wrote, so oxidation states are not
re-derived and cannot drift from what Script 1 recorded.

1. NO SHANNON ENTRY AT THE FORMAL OXIDATION STATE  (radius is NaN)

   Fe5+, Ni+, Co+, Co6+, Cu4+, Cu8+ have no Shannon radius.  A linear fit of
   r against oxidation state, over every tabulated state of that element AT
   CN 6, is extrapolated to the requested state.  Guarded to 0.2-1.8 A: an
   extrapolation outside that range is refused and the row stays NaN rather
   than receiving a nonsensical number.

2. CN-INCONSISTENT INTERPOLATION  (radius present, CN_used is NaN)

   For a fractional mean valence such as Mn(4.095+), Script 1 interpolates
   between the neighbouring integer states.  Mn4+ has a CN-6 entry (0.53 A)
   but Mn5+ only has a CN-4 one (0.33 A), so the original interpolation
   silently blended an octahedral radius with a tetrahedral radius and set
   CN_used to NaN.  Here BOTH endpoints are forced to CN 6 — the missing
   endpoint is extrapolated from the CN-6 series instead of borrowing the
   tetrahedral value — so the result is octahedrally consistent and CN_used
   is a definite 6.

PROVENANCE COLUMN VALUES
------------------------
    B_site_radius_operation   exact | interpolated | extrapolated |
                              unresolved | unverified
    B_site_radius_cn_status   exact_cn6 | other_cn | mixed_cn | unknown | none
    B_site_radius_ox_extrapolated_flag
                              1 if ANY input to the number came from the
                              linear fit, including one endpoint of an
                              otherwise valid interpolation.  Use it to
                              exclude approximated rows from a sensitivity
                              test.  It is METADATA, not a descriptor.

WHAT IT DOES NOT DO
-------------------
  * Does not add or remove rows.
  * Does not touch A_site_ionic_radius or the A-site CN-fallback rows — Li+
    and Mg2+ have no CN-12 Shannon entry because they are too small for a
    12-coordinate A site, which is a dataset-membership question, not a
    lookup failure.
  * Does not decide whether these compounds belong in an RP dataset.  Several
    repaired rows (Fe5+ ferrates are tetrahedral FeO4, K3CoO2 is linear
    O-Co-O, Co6+ does not exist in oxides) have no BO6 octahedron at all, so
    their tolerance and octahedral factors are arithmetically valid and
    physically meaningless.  The flag column is there so you can drop them.

SAFETY
------
  * Writes via a temporary file and os.replace(), so an interrupted job
    cannot leave a half-written CSV.
  * Before modifying an existing --output, saves <output>.bak
    (use --no-backup to skip).
  * If nothing needs repairing and no column is missing, the file is left
    alone entirely — mtime is not touched.

USAGE
    python features/repair_radius_features.py
    python features/repair_radius_features.py --input 2_RP.csv --output 2_RP.csv
    python features/repair_radius_features.py --dry-run
    python features/repair_radius_features.py --recreate    # rebuild from input
================================================================================
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import tempfile
import warnings
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from pymatgen.core import Species


# ── Constants ────────────────────────────────────────────────────────────────

_R_O: float = 1.40          # Shannon O2- at CN 6 (A)
_CN_B: int = 6              # octahedral B site
_R_MIN, _R_MAX = 0.2, 1.8   # sanity window for an extrapolated radius

_CN_ROMAN: dict[int, str] = {
    4: "IV", 5: "V", 6: "VI", 7: "VII", 8: "VIII", 9: "IX", 10: "X", 12: "XII",
}

# Columns this script computes and is therefore allowed to overwrite.
# Everything else in an existing --output is left exactly as it is.
_OWNED_COLS: tuple[str, ...] = (
    "B_site_ionic_radius", "B_site_radius_CN_used",
    "Goldschmidt_tolerance_factor", "Octahedral_factor",
    "B_site_radius_operation", "B_site_radius_cn_status",
    "B_site_radius_ox_extrapolated_flag",
)

# Columns that must be present (in the base table, or pulled from --input)
_REQUIRED_INPUTS: tuple[str, ...] = (
    "B_site", "B_site_oxidation_state", "A_site_ionic_radius",
)

# Candidate keys for aligning the existing output against --input
_KEY_CANDIDATES: tuple[str, ...] = ("material_id", "formula")


# ── Strict CN lookup ─────────────────────────────────────────────────────────

def _shannon_strict(el: str, ox: int, cn: int) -> Optional[float]:
    """
    Shannon radius for *el* at integer state *ox*, AT CN *cn* ONLY.

    Deliberately does NOT fall back to another CN.  Falling back is what
    produced the CN-inconsistent interpolation this script exists to fix.
    Spin priority: High Spin -> unspecified -> Low Spin, matching Script 1.
    """
    roman = _CN_ROMAN.get(cn)
    if roman is None:
        return None
    try:
        sp = Species(el, ox)
    except Exception:
        return None
    for spin in ("High Spin", "", "Low Spin"):
        try:
            r = sp.get_shannon_radius(roman, spin=spin)
            if r:
                return float(r)
        except Exception:
            continue
    return None


def _extrapolate_at_cn(el: str, ox: float, cn: int) -> Optional[float]:
    """
    Linear fit of r vs oxidation state across every tabulated state of *el*
    at CN *cn*, evaluated at *ox*.  Needs at least two points.  Returns None
    if the result falls outside the sanity window.
    """
    pts = [(float(c), r) for c in range(1, 10)
           if (r := _shannon_strict(el, c, cn)) is not None]
    if len(pts) < 2:
        return None
    slope, intercept = np.polyfit([p[0] for p in pts], [p[1] for p in pts], 1)
    r_est = float(slope * float(ox) + intercept)
    return r_est if _R_MIN <= r_est <= _R_MAX else None


def _radius_at_integer_state(el: str, ox: int, cn: int
                             ) -> tuple[Optional[float], str]:
    """(radius, 'shannon' | 'extrapolated' | 'unresolved') at a fixed CN."""
    r = _shannon_strict(el, ox, cn)
    if r is not None:
        return r, "shannon"
    r = _extrapolate_at_cn(el, float(ox), cn)
    if r is not None:
        return r, "extrapolated"
    return None, "unresolved"


def resolve_radius(el: str, ox: float, cn: int = _CN_B
                   ) -> tuple[Optional[float], Optional[int], str, str, float]:
    """
    Radius for one B-site cation at a possibly fractional oxidation state,
    with BOTH interpolation endpoints held at the same CN.

    Returns (radius, cn_used, operation, cn_status, extrapolated_flag).

    The three provenance facts are INDEPENDENT and are reported separately:
      operation   how the number was produced (exact / interpolated /
                  extrapolated / unresolved)
      cn_status   whether it is an octahedral radius (exact_cn6 / other_cn /
                  mixed_cn / none)
      flag        1 if ANY input to the number came from the linear fit,
                  including one endpoint of an otherwise valid interpolation
    A fractional state built from one tabulated and one extrapolated endpoint
    is therefore operation='interpolated', cn_status='exact_cn6', flag=1 —
    collapsing that into a single label would hide either the interpolation
    or the extrapolation.
    """
    if ox is None or (isinstance(ox, float) and np.isnan(ox)):
        return None, None, "unresolved", "none", 0.0

    lo, hi = int(np.floor(ox)), int(np.ceil(ox))

    if lo == hi:
        r, src = _radius_at_integer_state(el, lo, cn)
        if r is None:
            return None, None, "unresolved", "none", 0.0
        if src == "shannon":
            return r, cn, "exact", "exact_cn6", 0.0
        return r, cn, "extrapolated", "exact_cn6", 1.0

    r_lo, src_lo = _radius_at_integer_state(el, lo, cn)
    r_hi, src_hi = _radius_at_integer_state(el, hi, cn)

    if r_lo is not None and r_hi is not None:
        w = ox - lo
        r = float((1.0 - w) * r_lo + w * r_hi)
        flag = 1.0 if (src_lo == "extrapolated" or src_hi == "extrapolated") \
            else 0.0
        return r, cn, "interpolated", "exact_cn6", flag

    # Neither endpoint resolvable — extrapolate the fractional state directly
    # rather than snapping to whichever integer state happens to be tabulated.
    r = _extrapolate_at_cn(el, ox, cn)
    if r is None:
        return None, None, "unresolved", "none", 0.0
    return r, cn, "extrapolated", "exact_cn6", 1.0


# ── Derived quantities ───────────────────────────────────────────────────────

def goldschmidt(r_a: Optional[float], r_b: Optional[float]) -> Optional[float]:
    """t = (r_A + r_O) / (sqrt(2) * (r_B + r_O))"""
    if r_a is None or r_b is None or pd.isna(r_a) or pd.isna(r_b):
        return None
    return float((r_a + _R_O) / (np.sqrt(2) * (r_b + _R_O)))


def octahedral(r_b: Optional[float]) -> Optional[float]:
    """mu = r_B / r_O"""
    if r_b is None or pd.isna(r_b):
        return None
    return float(r_b / _R_O)


# ── Table plumbing: create vs augment ────────────────────────────────────────

def _pick_key(base: pd.DataFrame, src: pd.DataFrame) -> Optional[str]:
    """
    First column present and unique in BOTH tables, from _KEY_CANDIDATES.
    None means no usable key — the caller falls back to row order.
    """
    for k in _KEY_CANDIDATES:
        if k in base.columns and k in src.columns:
            if base[k].is_unique and src[k].is_unique:
                return k
    return None


def pull_missing_inputs(base: pd.DataFrame, src: pd.DataFrame,
                        needed: tuple[str, ...] = _REQUIRED_INPUTS
                        ) -> pd.DataFrame:
    """
    Copy any column in *needed* that *base* lacks across from *src*, aligned
    on a shared unique key (or row order if there is none and the lengths
    match).  Never overwrites a column base already has, and never changes
    base's row count.
    """
    missing = [c for c in needed if c not in base.columns]
    if not missing:
        return base

    out = base.copy()
    have = [c for c in missing if c in src.columns]
    absent = [c for c in missing if c not in src.columns]
    if absent:
        raise ValueError(
            f"columns needed but present in neither the existing output nor "
            f"--input: {absent}")

    key = _pick_key(out, src)
    if key is not None:
        print(f"  Pulling {have} from --input, aligned on '{key}'")
        mapped = src.set_index(key)
        for c in have:
            out[c] = out[key].map(mapped[c])
            n_unmatched = int(out[c].isna().sum())
            if n_unmatched:
                print(f"    WARNING: {n_unmatched} rows had no '{key}' match "
                      f"in --input for '{c}' — left NaN")
    elif len(out) == len(src):
        print(f"  Pulling {have} from --input by ROW ORDER "
              f"(no shared unique key column)")
        print("    WARNING: row-order alignment assumes both files are in the "
              "same order.")
        for c in have:
            out[c] = src[c].to_numpy()
    else:
        raise ValueError(
            f"cannot align --input ({len(src)} rows) with the existing output "
            f"({len(out)} rows): no shared unique key column "
            f"({', '.join(_KEY_CANDIDATES)}) and the row counts differ")
    return out


def _changed_cells(before: pd.DataFrame, after: pd.DataFrame,
                   cols: tuple[str, ...]) -> dict[str, int]:
    """Per-column count of cells whose value differs (NaN == NaN counts as same)."""
    counts: dict[str, int] = {}
    for c in cols:
        if c not in before.columns:
            counts[c] = -1                      # brand new column
            continue
        b, a = before[c], after[c]
        try:
            same = (b.isna() & a.isna()) | (b == a)
        except Exception:
            same = b.astype(str) == a.astype(str)
        counts[c] = int((~same).sum())
    return counts


def write_csv_atomic(df: pd.DataFrame, path: str) -> None:
    """
    Write via a temp file in the same directory, then os.replace().

    An interrupted job therefore cannot leave a half-written CSV.  The
    replacement keeps the original file's permission bits (mkstemp would
    otherwise leave it 0600, which on a shared cluster filesystem would
    quietly make the file unreadable to collaborators); a brand new file
    gets the usual umask-derived mode.
    """
    directory = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(directory, exist_ok=True)

    mode: Optional[int] = None
    if os.path.exists(path):
        mode = os.stat(path).st_mode & 0o777
    else:
        umask = os.umask(0)
        os.umask(umask)
        mode = 0o666 & ~umask

    fd, tmp = tempfile.mkstemp(suffix=".csv.tmp", dir=directory)
    os.close(fd)
    try:
        df.to_csv(tmp, index=False)
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def backup_file(path: str) -> str:
    """Copy *path* to <path>.bak (timestamped if .bak already exists)."""
    bak = f"{path}.bak"
    if os.path.exists(bak):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        bak = f"{path}.{stamp}.bak"
    shutil.copy2(path, bak)
    return bak


# ── Repair ───────────────────────────────────────────────────────────────────

def _classify_existing(el_label: str, ox, cn_used) -> tuple[str, str, float]:
    """
    Provenance of a radius THIS SCRIPT DID NOT RECOMPUTE, reconstructed from
    the oxidation state and CN that Script 1 recorded.  Returns the same
    (operation, cn_status, flag) triple as resolve_radius.

    Never returns operation='exact' unless a Shannon entry genuinely exists —
    labelling untouched rows 'exact' would assert a check never performed.
    """
    elements = [s.strip() for s in re.split(r"[;,/+]", str(el_label)) if s.strip()]
    if len(elements) != 1 or ox is None or pd.isna(ox):
        return "unverified", "unknown", 0.0
    el = elements[0]
    lo, hi = int(np.floor(float(ox))), int(np.ceil(float(ox)))

    if lo == hi:
        if _shannon_strict(el, lo, _CN_B) is not None:
            return "exact", "exact_cn6", 0.0
        if pd.notna(cn_used) and _shannon_strict(el, lo, int(cn_used)) is not None:
            return "exact", "other_cn", 0.0
        return "unverified", "unknown", 0.0

    both_cn6 = (_shannon_strict(el, lo, _CN_B) is not None
                and _shannon_strict(el, hi, _CN_B) is not None)
    if both_cn6:
        return "interpolated", "exact_cn6", 0.0
    if pd.isna(cn_used):
        return "interpolated", "mixed_cn", 0.0
    return "interpolated", "other_cn", 0.0


def repair(df: pd.DataFrame, legacy_single_endpoint: bool = False,
           force_cn6: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns (repaired_df, changelog_df).  Row count is never altered, and no
    column outside _OWNED_COLS is written.
    """
    missing = [c for c in _REQUIRED_INPUTS if c not in df.columns]
    if missing:
        raise ValueError(f"input is missing required columns: {missing}")

    out = df.copy()
    n_before = len(out)

    # The four target columns may be absent entirely (a base table that has
    # never been through this script).  Create them as NaN so the repair
    # loop has somewhere to write, and so a fresh table is fully populated.
    for c in ("B_site_ionic_radius", "B_site_radius_CN_used",
              "Goldschmidt_tolerance_factor", "Octahedral_factor"):
        if c not in out.columns:
            print(f"  '{c}' absent — creating it")
            out[c] = np.nan

    # ── dtype normalisation (matters only in AUGMENT mode) ───────────────
    # In augment mode the dtypes come from whatever pandas inferred off disk,
    # and a CSV round-trip changes them: an all-NaN provenance column comes
    # back as float64, and a gap-free B_site_radius_CN_used comes back as
    # int64.  Writing a string label into the former, or NaN into the latter,
    # raises LossySetitemError mid-loop.  Normalise once, up front.
    for c in ("B_site_ionic_radius", "B_site_radius_CN_used",
              "Goldschmidt_tolerance_factor", "Octahedral_factor",
              "B_site_radius_ox_extrapolated_flag"):
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce").astype("float64")
    for c in ("B_site_radius_operation", "B_site_radius_cn_status"):
        if c in out.columns and out[c].dtype != object:
            out[c] = out[c].astype(object)

    # Provenance written by an earlier run is PRESERVED.  _classify_existing()
    # reconstructs provenance from the Shannon tables, so re-classifying an
    # already repaired row would mislabel it: an extrapolated Fe5+ radius has
    # no table entry to find and would be demoted to 'unverified', silently
    # destroying the audit trail.  Only unclassified rows are examined.
    prov = ("B_site_radius_operation", "B_site_radius_cn_status",
            "B_site_radius_ox_extrapolated_flag")
    preexisting = all(c in out.columns for c in prov)
    if preexisting:
        print("  NOTE: provenance columns already present — this file was "
              "repaired by an earlier run.")
        print("        Existing provenance is kept; only unclassified rows "
              "are re-examined.")
        to_classify = out["B_site_radius_operation"].isna()
    else:
        # object dtype for the two string columns — initialising them as NaN
        # makes them float64, and assigning a label into a float column raises.
        out["B_site_radius_operation"] = pd.Series(pd.NA, index=out.index,
                                                   dtype=object)
        out["B_site_radius_cn_status"] = pd.Series(pd.NA, index=out.index,
                                                   dtype=object)
        out["B_site_radius_ox_extrapolated_flag"] = np.nan
        to_classify = pd.Series(True, index=out.index)

    for i in out.index[to_classify]:
        op, st, fl = _classify_existing(str(out.at[i, "B_site"]),
                                        out.at[i, "B_site_oxidation_state"],
                                        out.at[i, "B_site_radius_CN_used"])
        out.at[i, "B_site_radius_operation"] = op
        out.at[i, "B_site_radius_cn_status"] = st
        out.at[i, "B_site_radius_ox_extrapolated_flag"] = fl

    # DEFAULT SCOPE — three genuine defects:
    #   (a) radius is NaN                  no Shannon entry at that state
    #   (b) cn_status == 'mixed_cn'        interpolation blended two CNs
    #   (c) cn_status == 'other_cn' on a fractional state: Script 1's
    #       single-endpoint branch returned the one tabulated endpoint
    #       UNCHANGED, so Ni(1.33+), Ni(1.5+) and Ni(1.83+) all received the
    #       Ni2+ radius while recording a clean CN_used = 6.  Nothing in a
    #       NaN audit can detect this, which is why it is repaired BY DEFAULT.
    #       --legacy-single-endpoint reproduces the old numbers.
    needs = (out["B_site_ionic_radius"].isna()
             | (out["B_site_radius_cn_status"] == "mixed_cn"))
    if not legacy_single_endpoint:
        needs = needs | ((out["B_site_radius_operation"] == "interpolated")
                         & (out["B_site_radius_cn_status"] == "other_cn"))
    # A row already marked 'unresolved' was attempted and refused by the
    # sanity guard.  Re-attempting it on every run changes nothing but does
    # rewrite the changelog, which would clobber the real one.  Skip it.
    if preexisting:
        needs = needs & (out["B_site_radius_operation"] != "unresolved")

    if force_cn6:
        # Also rewrite integer-state rows whose radius is a correct entry at
        # another CN (Fe6+ / Mn6+ really ARE tetrahedral).  Trades a true
        # radius for a consistent one — off by default.
        needs = needs | ((out["B_site_radius_operation"] == "exact")
                         & (out["B_site_radius_cn_status"] == "other_cn"))

    log: list[dict] = []
    for idx in out.index[needs]:
        el_label = str(out.at[idx, "B_site"])
        elements = [s.strip() for s in re.split(r"[;,/+]", el_label) if s.strip()]
        if len(elements) != 1:
            continue
        el = elements[0]
        ox = out.at[idx, "B_site_oxidation_state"]
        if pd.isna(ox):
            continue

        r_new, cn_new, op, cn_st, flag = resolve_radius(el, float(ox), _CN_B)
        r_old = out.at[idx, "B_site_ionic_radius"]

        out.at[idx, "B_site_ionic_radius"] = r_new if r_new is not None else np.nan
        out.at[idx, "B_site_radius_CN_used"] = cn_new if cn_new is not None else np.nan
        out.at[idx, "B_site_radius_operation"] = op
        out.at[idx, "B_site_radius_cn_status"] = cn_st
        out.at[idx, "B_site_radius_ox_extrapolated_flag"] = flag

        r_a = out.at[idx, "A_site_ionic_radius"]
        t_new, mu_new = goldschmidt(r_a, r_new), octahedral(r_new)
        out.at[idx, "Goldschmidt_tolerance_factor"] = \
            t_new if t_new is not None else np.nan
        out.at[idx, "Octahedral_factor"] = mu_new if mu_new is not None else np.nan

        log.append({
            "material_id": out.at[idx, "material_id"]
            if "material_id" in out.columns else idx,
            "formula": out.at[idx, "formula"] if "formula" in out.columns else "",
            "B_site": el, "B_site_oxidation_state": ox,
            "r_B_before": r_old, "r_B_after": r_new,
            "operation": op, "cn_status": cn_st, "extrapolated_flag": flag,
            "t_after": t_new, "mu_after": mu_new,
        })

    assert len(out) == n_before, "row count changed — this must never happen"
    return out, pd.DataFrame(log)


# ── Reporting ────────────────────────────────────────────────────────────────

_TARGET = ("B_site_ionic_radius", "B_site_radius_CN_used",
           "Goldschmidt_tolerance_factor", "Octahedral_factor")


def report(before: pd.DataFrame, after: pd.DataFrame, log: pd.DataFrame,
           mode: str) -> None:
    w = 78
    print(f"\n{'─' * w}")
    print(f"  mode: {mode.upper()}  |  {len(after)} rows  |  "
          f"{len(before.columns)} -> {len(after.columns)} columns")
    print(f"{'─' * w}")

    # What this run touched, column by column
    added = [c for c in _OWNED_COLS if c not in before.columns]
    kept = [c for c in before.columns if c not in _OWNED_COLS]
    changes = _changed_cells(before, after, _OWNED_COLS)

    print(f"\n── Columns written by this run {'─' * 45}")
    for c in _OWNED_COLS:
        n = changes[c]
        state = "ADDED" if n == -1 else (f"{n} cells changed" if n else "unchanged")
        print(f"    {c:<42}{state:>22}")
    if added:
        print(f"\n    {len(added)} new column(s) appended at the end of the file")
    print(f"    {len(kept)} pre-existing column(s) left untouched")
    if mode == "augment" and kept:
        preview = ", ".join(kept[:6]) + (" …" if len(kept) > 6 else "")
        print(f"      ({preview})")

    print(f"\n  {'column':<34}{'NaN before':>12}{'NaN after':>12}")
    for c in _TARGET:
        n_before = int(before[c].isna().sum()) if c in before.columns else len(before)
        print(f"  {c:<34}{n_before:>12}{int(after[c].isna().sum()):>12}")

    if not log.empty:
        print(f"\n── Rows repaired ({len(log)}) {'─' * 48}")
        show = log.copy()
        for c in ("r_B_before", "r_B_after", "t_after", "mu_after"):
            show[c] = show[c].map(lambda v: "NaN" if pd.isna(v) else f"{v:.4f}")
        with pd.option_context("display.max_rows", 60):
            print(show.to_string(index=False))

    print(f"\n── Radius provenance (operation x CN status) {'─' * 31}")
    ct = pd.crosstab(after["B_site_radius_operation"],
                     after["B_site_radius_cn_status"])
    print(ct.to_string())
    n_flag = int(after["B_site_radius_ox_extrapolated_flag"].sum())
    print(f"\n    rows with an extrapolated input (flag == 1): {n_flag}")
    print("    (includes interpolations where ONE endpoint was extrapolated —")
    print("     the value is interpolated, but not purely from tabulated data)")

    still = after[list(_TARGET)].isna().sum()
    still = still[still > 0]
    if not still.empty:
        print(f"\n── Still NaN {'─' * 63}")
        for c, n in still.items():
            print(f"    {c:<40}{n:>5}")
        bad = after[after["B_site_ionic_radius"].isna()]
        cols = [c for c in ("material_id", "formula", "B_site",
                            "B_site_oxidation_state") if c in bad.columns]
        if not bad.empty and cols:
            print(bad[cols].to_string(index=False))
            print("    Extrapolation refused by the 0.2-1.8 A sanity guard.")
            print("    Leave as NaN — a negative or absurd radius would be")
            print("    worse than a missing one.")

    if "Octahedral_factor" in after.columns:
        flagged = after[after["B_site_radius_ox_extrapolated_flag"] == 1]
        if not flagged.empty:
            mu = flagged["Octahedral_factor"].dropna()
            odd = int(((mu < 0.414) | (mu > 0.732)).sum())
            if odd:
                print(f"\n  WARNING: {odd} of {len(flagged)} extrapolated rows "
                      f"fall outside the conventional 0.414-0.732")
                print("  octahedral-factor range.  This script reads no "
                      "structure file and measures no actual")
                print("  coordination number — it only observes that mu is out "
                      "of range, which is a hint,")
                print("  not proof, that the B site is not octahedral.  Inspect "
                      "the real B-site")
                print("  coordination and the oxidation-state assignment before "
                      "using t or mu for these rows.")
    print(f"\n{'─' * w}")


# ── CLI ──────────────────────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser(
        description="Add / repair the radius-dependent composition columns. "
                    "Creates --output if it does not exist; otherwise adds the "
                    "columns to the existing --output without disturbing any "
                    "other column in it.")
    p.add_argument("--input", default="2_RP_perovskites_TM_MAG.csv",
                   help="Source table. Used as the base in CREATE mode, and "
                        "in AUGMENT mode only to supply columns the existing "
                        "output is missing.")
    p.add_argument("--output", default="2_RP_perovskites_TM_MAG.csv",
                   help="Table to create or augment. If it exists, it is the "
                        "base and is updated in place.")
    p.add_argument("--log", default="radius_repair_log.csv",
                   help="Changelog of every repaired row. Appended to (with a "
                        "run_timestamp column) if it already exists.")
    p.add_argument("--recreate", action="store_true",
                   help="Force CREATE mode even if --output exists: rebuild "
                        "from --input, DISCARDING any column the existing "
                        "output has that --input does not.")
    p.add_argument("--legacy-single-endpoint", action="store_true",
                   help="Reproduce Script 1's old behaviour: for a fractional "
                        "state with only one tabulated endpoint, keep that "
                        "endpoint's radius unchanged. Off by default because "
                        "it is physically wrong; use only to regenerate "
                        "previous outputs.")
    p.add_argument("--force-cn6", action="store_true",
                   help="ALSO rewrite rows whose radius came from a CN other "
                        "than 6, forcing every B radius to CN 6. Changes ~22 "
                        "rows that currently hold correct tetrahedral radii.")
    p.add_argument("--no-backup", action="store_true",
                   help="Do not save <output>.bak before modifying an "
                        "existing output file.")
    p.add_argument("--dry-run", action="store_true",
                   help="Report only; write nothing.")
    args = p.parse_args()

    out_exists = os.path.exists(args.output)
    same_path = os.path.abspath(args.input) == os.path.abspath(args.output)

    # ── Decide the mode and load the base table ──────────────────────────
    if out_exists and not args.recreate:
        mode = "augment"
        print(f"Output exists : {args.output}")
        print("Mode          : AUGMENT — adding the radius columns to this "
              "file;")
        print("                every other column in it is left untouched.")
        base = pd.read_csv(args.output)
        print(f"  Base shape  : {base.shape}")

        # Anything we need but the existing file lacks comes from --input
        if any(c not in base.columns for c in _REQUIRED_INPUTS):
            if not os.path.exists(args.input):
                raise SystemExit(
                    f"the existing output is missing "
                    f"{[c for c in _REQUIRED_INPUTS if c not in base.columns]} "
                    f"and --input ({args.input}) does not exist to supply them")
            src = pd.read_csv(args.input)
            print(f"  Reading     : {args.input}  {src.shape}")
            base = pull_missing_inputs(base, src)
    else:
        mode = "create"
        if args.recreate and out_exists:
            print(f"Output exists : {args.output}")
            print("Mode          : CREATE (--recreate) — REBUILDING from "
                  "--input.")
            print("                WARNING: any column the existing output "
                  "has that --input")
            print("                does not will be LOST.")
        else:
            print(f"Output missing: {args.output}")
            print("Mode          : CREATE — building it from --input.")
        if not os.path.exists(args.input):
            raise SystemExit(f"--input does not exist: {args.input}")
        base = pd.read_csv(args.input)
        print(f"  Base shape  : {base.shape}")

    if same_path and mode == "augment" and not args.dry_run:
        print("  NOTE: --input and --output are the same file; it is updated "
              "in place.")

    # ── Compute ──────────────────────────────────────────────────────────
    out, log = repair(base, force_cn6=args.force_cn6,
                      legacy_single_endpoint=args.legacy_single_endpoint)

    if args.dry_run:
        report(base, out, log, mode)
        print("Dry run — nothing written.")
        return

    # ── Nothing to do?  Leave the file alone entirely ─────────────────────
    new_cols = [c for c in _OWNED_COLS if c not in base.columns]
    changed = sum(n for n in _changed_cells(base, out, _OWNED_COLS).values()
                  if n > 0)
    if mode == "augment" and not new_cols and changed == 0:
        report(base, out, log, mode)
        print("Nothing to add or repair — existing output left untouched "
              "(not rewritten).")
        return

    # ── Write FIRST, report second ───────────────────────────────────────
    # The report is long; if stdout is a closed pipe (`| head`) printing it
    # first would kill the process before the CSV was ever written.
    if out_exists and not args.no_backup:
        bak = backup_file(args.output)
        print(f"Backup  : {bak}")

    write_csv_atomic(out, args.output)
    verb = "Created" if mode == "create" else "Updated"
    print(f"{verb} : {args.output}  ({out.shape[0]} rows x {out.shape[1]} cols)")

    if not log.empty:
        log_out = log.copy()
        log_out.insert(0, "run_timestamp",
                       datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        if os.path.exists(args.log):
            log_out.to_csv(args.log, mode="a", header=False, index=False)
            print(f"Appended: {args.log}  ({len(log_out)} rows)")
        else:
            write_csv_atomic(log_out, args.log)
            print(f"Wrote   : {args.log}  ({len(log_out)} rows)")

    report(base, out, log, mode)


if __name__ == "__main__":
    try:
        main()
    except BrokenPipeError:
        # stdout was closed early (e.g. `… | head`).  The CSV is already
        # written by this point; exit quietly rather than with a traceback.
        try:
            os.close(1)
        except OSError:
            pass
