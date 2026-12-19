#!/usr/bin/env python
# coding: utf-8
"""
Script 1 — RP Perovskite Feature Engineering (site-weighted, corrected)
=======================================================================
Stage : Pre-VASP (no DFT files needed)
Input : 1_RP_perovskites_TM_MAG.csv
Output: 2_RP_perovskites_TM_MAG.csv

This version fully supports MIXED A/B sites (labels such as "La;Sr" or
"Fe;Co").  All site descriptors are composition-weighted over the site's
constituent elements, with fractions derived from the formula itself.

Groups written
--------------
Group  1  Structural identifiers   — pass-through from input CSV
            material_id, formula, A_site, B_site, Anion
            + spacegroup_symbol, spacegroup_number, crystal_system  (if present)

Group  2  Composition descriptors  — computed from formula + element tables
            num_atoms, num_elements
            B_site_d_electron_count            (IONIC definition, see notes)
            B_site_ionic_radius, A_site_ionic_radius
            A_site_radius_CN_used, B_site_radius_CN_used
            Radius_CN_fallback_flag            (metadata, not a descriptor)
            A_site_electronegativity, B_site_electronegativity
            A_site_oxidation_state, B_site_oxidation_state
            B_site_valence_electron_count
            Goldschmidt_tolerance_factor, Octahedral_factor

Group  3  Magpie fingerprint       — 132 features via matminer
            magpie_fp_0 … magpie_fp_131

Group 14  RP-specific descriptors  — computed from formula + element tables
            RP_layer_number                    (read from input OR inferred)
            B_site_mixing_entropy              (entropy over B-site ONLY)
            B_site_mixing_fraction             (1 − max_i x_i)

VASP metadata                      — pass-through if in CSV, else NaN placeholder
            encut, kpoints_density, smearing_width
            hubbard_U_B, vdw_correction, scf_iterations

Column order in output
----------------------
[G1 identifiers] | [G2 composition] | [G14 RP] | [VASP meta] | [G3 Magpie]

Usage
-----
    python features/01_add_composition_features.py
    python features/01_add_composition_features.py --input my.csv --output out.csv

Implementation notes
--------------------
Site labels & fractions
    A_site / B_site labels may contain multiple elements separated by
    ';' (also ',', '/', '+').  Site fractions x_i are computed from the
    formula: x_i = n_i / Σ_j n_j over the site's elements only.

A_site_electronegativity / B_site_electronegativity
    Site-weighted Pauling electronegativity:  χ_site = Σ_i x_i χ_i.

A_site_oxidation_state / B_site_oxidation_state
    Per-element oxidation states from pymatgen's guesser (amount-weighted
    if the guesser assigns several states to one element).  If the guesser
    resolves no B-site element (typical for fractional formulas), the mean
    B valence is derived from CHARGE NEUTRALITY assuming O²⁻:
        OS_B = (2·n_O − Σ_A n_A·OS_A) / n_B
    (e.g. La1.5Sr0.5NiO4 → Ni²·⁵⁺), with curated tables as the last
    resort.  Site values are the composition-weighted mean and are kept
    as FLOATS — fractional mean states (e.g. +2.5) are preserved, never
    truncated.

A_site_ionic_radius / B_site_ionic_radius
    Site-weighted Shannon radii:  r_site = Σ_i x_i r_i(ox_i, CN).
    B-site at CN 6 (octahedral), A-site at CN 12 (cubo-octahedral).
    Fractional per-element oxidation states (mean valence, e.g. Ni²·⁵⁺)
    are handled by LINEAR INTERPOLATION between the two neighbouring
    integer-state Shannon radii, since the tables only hold integer
    states; if only one endpoint exists, that endpoint's radius is used.
    Spin priority: High Spin → unspecified → Low Spin.  This is a
    modelling choice (relevant for Co/Fe/Mn/Ni oxides) — documented here
    deliberately.  If the requested CN is missing from the Shannon table
    a fallback CN is tried and the CN actually used is RECORDED in
    A_site_radius_CN_used / B_site_radius_CN_used so descriptor
    consistency can be audited (filter on these columns if strict CN
    consistency is required for ML).

B_site_d_electron_count
    NOMINAL IONIC d count (not neutral-atom):
        d = group_number − oxidation_state        (transition metals)
    e.g. Fe³⁺ → 8−3 = 5,  Co³⁺ → 9−3 = 6,  Ni²⁺ → 10−2 = 8.
    Post-TM cations (Ga³⁺, Ge⁴⁺, In³⁺, Sn⁴⁺) → 10 (filled d shell);
    Al³⁺ → 0.  Site-weighted over mixed B sites.
    (Renamed from B_site_d_electrons, which used the neutral-atom count.)

B_site_valence_electron_count
    Site-weighted:  VE_B = Σ_i x_i VE_i, from Element(symbol).group
    (group number for d-block; group−10 for p-block), so no manual
    table maintenance is required.
    e.g. Fe₀.₅Co₀.₅ → 0.5·8 + 0.5·9 = 8.5.

Goldschmidt_tolerance_factor
    t = (r_A + r_O) / (√2 · (r_B + r_O)),  r_O = 1.40 Å (Shannon O²⁻, CN 6).

Octahedral_factor
    μ = r_B / r_O.

RP_layer_number
    Layer number n for RP phases A_{n+1}B_nO_{3n+1}.
    Resolution order:
      1. explicit input column: RP_layer_number, RP_layer_number_n,
         RP_n, rp_n, n (first non-NaN found);
      2. inferred from stoichiometry using BOTH
             n = B / (A − B)     and     n = B / (O − 3B)
         with a mutual agreement check (|Δn| ≤ 0.05); the result is
         snapped to the nearest POSITIVE INTEGER (n = 1, 2, 3, …).
         Disagreement, non-physical values, or non-integer results
         → NaN, since fractional n is not a valid RP member.

B_site_mixing_entropy
    Ideal configurational mixing entropy over the B SITE ONLY
    (dimensionless, per site, natural log):
        S_mix,B = −Σ_i x_i ln x_i
    Pure B site (e.g. La₂NiO₄) → 0 exactly.
    Fe₀.₅Co₀.₅ → ln 2 ≈ 0.6931.
    (Replaces the previous Composition_entropy column, which incorrectly
    mixed A-site, B-site and oxygen fractions.)

B_site_mixing_fraction
    f_mix = 1 − max_i x_i.   Pure site → 0;  50/50 mix → 0.5.

num_atoms
    Kept as FLOAT — fractional formula amounts are not discarded.

Magpie
    132 features = 22 elemental properties × 6 statistics
    (min, max, range, mean, avg_dev, mode).
"""

from __future__ import annotations

import argparse
import re
import warnings
from typing import Optional

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from pymatgen.core import Composition, Element, Species
from matminer.featurizers.composition import ElementProperty

# ── Constants ────────────────────────────────────────────────────────────────

# Shannon O²⁻ ionic radius at CN 6 (Å)
_R_O: float = 1.40

# pymatgen's get_shannon_radius() requires Roman numeral CN strings
_CN_ROMAN: dict[int, str] = {
    4: "IV", 5: "V", 6: "VI", 7: "VII", 8: "VIII",
    9: "IX", 10: "X", 12: "XII",
}

# Curated fallback oxidation states for A-site cations in TM oxides
_A_OX: dict[str, float] = {
    "La": 3, "Pr": 3, "Nd": 3, "Pm": 3, "Sm": 3, "Eu": 3,
    "Gd": 3, "Tb": 3, "Dy": 3, "Ho": 3, "Er": 3, "Tm": 3,
    "Yb": 3, "Lu": 3, "Y":  3, "Sc": 3, "Bi": 3,
    "Ba": 2, "Sr": 2, "Ca": 2, "Mg": 2, "Pb": 2,
    "Na": 1, "K":  1, "Rb": 1, "Cs": 1, "Li": 1,
}

# Curated fallback oxidation states for B-site TM cations
_B_OX: dict[str, float] = {
    "Ti": 4, "Zr": 4, "Hf": 4,
    "V":  4, "Nb": 5, "Ta": 5,
    "Cr": 3, "Mo": 4, "W":  4,
    "Mn": 3, "Fe": 3, "Co": 3, "Ni": 2, "Cu": 2, "Zn": 2,
    "Ru": 4, "Rh": 3, "Ir": 4, "Os": 4, "Pd": 4, "Pt": 4,
    "Al": 3, "Ga": 3, "In": 3,
    "Ge": 4, "Sn": 4,
}

# Explicit input column names accepted for the RP layer number, in priority order
_RP_N_COLUMNS: tuple[str, ...] = (
    "RP_layer_number", "RP_layer_number_n", "RP_n", "rp_n", "n",
)

# VASP run-settings columns — passed through or written as NaN placeholders
_VASP_META: list[str] = [
    "encut", "kpoints_density", "smearing_width",
    "hubbard_U_B", "vdw_correction", "scf_iterations",
]

# Magpie featurizer — initialised once at import time (loading takes ~2 s)
_MAGPIE = ElementProperty.from_preset("magpie")
_MAGPIE.set_n_jobs(1)          # avoid joblib fork issues in HPC environments
_N_MAGPIE: int = len(_MAGPIE.feature_labels())

# ── Site parsing ─────────────────────────────────────────────────────────────

def _split_site_label(label: str) -> list[str]:
    """'La;Sr' → ['La', 'Sr'].  Accepts ';', ',', '/', '+' as separators."""
    return [s.strip() for s in re.split(r"[;,/+]", str(label)) if s.strip()]


def _site_fractions(formula: str, site_label: str) -> dict[str, float]:
    """
    Composition fractions x_i of each element on a site, normalised WITHIN
    the site:  x_i = n_i / Σ_j n_j  over the site's elements only.

    Fractions come from the formula, so 'La;Sr' in La1.5Sr0.5NiO4 yields
    {'La': 0.75, 'Sr': 0.25}.  If the site's elements cannot be found in
    the formula (misspelled label, bad metadata), returns {} — descriptors
    for that row become NaN rather than being computed from fabricated
    fractions.
    """
    elements = _split_site_label(site_label)
    if not elements:
        return {}
    amounts: dict[str, float] = {}
    try:
        comp = Composition(formula)
        for el in elements:
            amounts[el] = float(comp[Element(el)])
    except Exception:
        amounts = {}
    total = sum(amounts.values())
    if total <= 0:
        # Site element(s) absent from the formula (misspelled label or
        # bad metadata).  Return {} so downstream descriptors become NaN
        # and the row surfaces in the NaN report — do NOT silently
        # fabricate equal fractions.
        return {}
    return {el: amt / total for el, amt in amounts.items()}


# ── Oxidation states ─────────────────────────────────────────────────────────

def _guess_ox_map(formula: str) -> dict[str, float]:
    """
    Per-element oxidation states from pymatgen's guesser.
    If the guesser assigns several states to one element, returns the
    amount-weighted mean (kept as float — never truncated).
    """
    try:
        oxi = Composition(formula).add_charges_from_oxi_state_guesses(max_sites=-1)
    except Exception:
        return {}
    acc: dict[str, list[tuple[float, float]]] = {}
    for sp, amt in oxi.items():
        try:
            acc.setdefault(sp.symbol, []).append((float(sp.oxi_state), float(amt)))
        except Exception:
            continue
    out: dict[str, float] = {}
    for sym, pairs in acc.items():
        tot = sum(a for _, a in pairs)
        out[sym] = (sum(o * a for o, a in pairs) / tot) if tot > 0 else pairs[0][0]
    return out


def _element_ox(el: str, ox_map: dict[str, float], site: str) -> float:
    """Oxidation state for one element: guesser result → curated fallback."""
    v = ox_map.get(el)
    if v is not None and v != 0:
        return float(v)
    table = _A_OX if site == "A" else _B_OX
    if el in table:
        return float(table[el])
    # last resort: check the other table, then assume +3
    other = _B_OX if site == "A" else _A_OX
    return float(other.get(el, 3))


def _site_ox(fracs: dict[str, float], ox_map: dict[str, float], site: str
             ) -> Optional[float]:
    """Composition-weighted mean oxidation state:  OS = Σ_i x_i OS_i (float)."""
    if not fracs:
        return None
    return float(sum(x * _element_ox(el, ox_map, site) for el, x in fracs.items()))


def _b_ox_charge_balance(formula: str, a_fracs: dict[str, float],
                         b_fracs: dict[str, float], ox_map: dict[str, float]
                         ) -> Optional[float]:
    """
    Mean B-site oxidation state from charge neutrality (pure oxides only):
        OS_B = (2·n_O − Σ_A n_A·OS_A) / n_B
    Used when the pymatgen guesser fails (common for fractional formulas
    such as La1.5Sr0.5NiO4, where the correct mean valence is Ni²·⁵⁺).
    Returns None unless O is the sole anion and the result is physical.
    """
    try:
        comp = Composition(formula)
        site_els = set(a_fracs) | set(b_fracs) | {"O"}
        if any(el.symbol not in site_els for el in comp.elements):
            return None                       # non-oxide anions present
        n_O = float(comp[Element("O")])
        n_B = sum(float(comp[Element(el)]) for el in b_fracs)
        if n_B <= 0 or n_O <= 0:
            return None
        a_charge = sum(float(comp[Element(el)]) * _element_ox(el, ox_map, "A")
                       for el in a_fracs)
        ox = (2.0 * n_O - a_charge) / n_B
        return float(ox) if 0.5 <= ox <= 8.5 else None
    except Exception:
        return None


# ── Shannon radii ────────────────────────────────────────────────────────────

def _shannon_r(symbol: str, ox: int, cn: int = 6
               ) -> tuple[Optional[float], Optional[int]]:
    """
    Shannon ionic radius (Å) for *symbol* at oxidation state *ox*.
    Tries the requested CN first, then falls back across common CNs.
    Spin priority: High Spin → unspecified → Low Spin (documented choice).

    Returns (radius, cn_actually_used) so descriptor consistency can be
    audited; (None, None) if no entry exists at any CN.
    """
    try:
        sp = Species(symbol, ox)
    except Exception:
        return None, None

    cn_priority = [cn] + [c for c in (6, 8, 4, 12, 9, 7, 5) if c != cn]
    for c in cn_priority:
        roman = _CN_ROMAN.get(c)
        if not roman:
            continue
        for spin in ("High Spin", "", "Low Spin"):
            try:
                r = sp.get_shannon_radius(roman, spin=spin)
                if r:
                    return float(r), c
            except Exception:
                continue

    # Last resort: pymatgen's own default (CN unknown → recorded as None)
    try:
        r = sp.ionic_radius
        return (float(r), None) if r else (None, None)
    except Exception:
        return None, None


def _element_radius(el: str, ox: float, cn: int
                    ) -> tuple[Optional[float], Optional[int]]:
    """
    Shannon radius for one element at a possibly FRACTIONAL oxidation state.

    Integer ox → direct lookup.
    Fractional ox (mean-valence sites, e.g. Ni²·⁵⁺) → linear interpolation
    between the two neighbouring integer states:
        r(ox) = (1−w)·r(⌊ox⌋) + w·r(⌈ox⌉),   w = ox − ⌊ox⌋
    (standard practice, since Shannon tables only hold integer states).
    If either endpoint is missing, falls back to the nearest integer state;
    (None, None) if nothing resolves.
    """
    lo, hi = int(np.floor(ox)), int(np.ceil(ox))
    if lo == hi:
        return _shannon_r(el, lo, cn=cn)
    r_lo, c_lo = _shannon_r(el, lo, cn=cn)
    r_hi, c_hi = _shannon_r(el, hi, cn=cn)
    if r_lo is not None and r_hi is not None:
        w = ox - lo
        cn_used = c_lo if (c_lo is not None and c_lo == c_hi) else None
        return float((1.0 - w) * r_lo + w * r_hi), cn_used
    # Only one neighbouring integer state has a Shannon entry — use it
    # directly (round() could pick the missing one, and Python's banker's
    # rounding makes round(2.5) == 2 besides).
    if r_lo is not None:
        return r_lo, c_lo
    if r_hi is not None:
        return r_hi, c_hi
    return None, None


def _site_radius(fracs: dict[str, float], ox_map: dict[str, float],
                 site: str, cn: int
                 ) -> tuple[Optional[float], Optional[float]]:
    """
    Site-weighted Shannon radius:  r_site = Σ_i x_i · r_i(ox_i, CN).
    Fractional per-element oxidation states are handled by interpolation
    (see _element_radius).  Returns (radius, cn_used).  cn_used is the
    common CN if all elements resolved at the same CN, else NaN (mixed
    CNs — flag for auditing).
    Returns (None, None) if any constituent element has no Shannon entry.
    """
    if not fracs:
        return None, None
    r_total = 0.0
    cns_used: list[Optional[int]] = []
    for el, x in fracs.items():
        r, c = _element_radius(el, _element_ox(el, ox_map, site), cn=cn)
        if r is None:
            return None, None
        r_total += x * r
        cns_used.append(c)
    if all(c is not None for c in cns_used) and len(set(cns_used)) == 1:
        cn_used: Optional[float] = float(cns_used[0])
    else:
        cn_used = np.nan
    return float(r_total), cn_used


# ── Electronic-structure descriptors ─────────────────────────────────────────

def _electronegativity(fracs: dict[str, float]) -> Optional[float]:
    """Site-weighted Pauling electronegativity:  χ = Σ_i x_i χ_i."""
    if not fracs:
        return None
    total = 0.0
    for el, x in fracs.items():
        try:
            total += x * float(Element(el).X)
        except Exception:
            return None
    return float(total)


def _ionic_d_count_element(el: str, ox: float) -> Optional[float]:
    """
    Nominal ionic d-electron count for one B-site cation:
        d = group_number − oxidation_state   (transition metals)
    Post-TM p-block cations (Ga, Ge, In, Sn) → 10 (filled 3d/4d shell);
    Al → 0 (no d electrons).  Clipped to [0, 10].
    """
    try:
        e = Element(el)
        if e.is_transition_metal:
            return float(np.clip(e.group - ox, 0.0, 10.0))
        if e.group > 12:                       # p-block
            return 10.0 if e.Z > 13 else 0.0   # Ga/Ge/In/Sn → 10; Al → 0
        return None
    except Exception:
        return None


def _b_site_d_count(fracs: dict[str, float], ox_map: dict[str, float]
                    ) -> Optional[float]:
    """Site-weighted ionic d count:  d_B = Σ_i x_i d_i."""
    if not fracs:
        return None
    total = 0.0
    for el, x in fracs.items():
        d = _ionic_d_count_element(el, _element_ox(el, ox_map, "B"))
        if d is None:
            return None
        total += x * d
    return float(total)


def _valence_electrons_element(el: str) -> Optional[float]:
    """
    Valence electron count from the periodic-table group:
    group number for the d-block (Fe → 8, Co → 9, Ni → 10, …);
    group − 10 for the p-block (Al/Ga/In → 3, Ge/Sn → 4).
    """
    try:
        e = Element(el)
        g = int(e.group)
        if g > 12:
            return float(g - 10)
        return float(g)
    except Exception:
        return None


def _b_site_valence_electrons(fracs: dict[str, float]) -> Optional[float]:
    """Site-weighted valence electron count:  VE_B = Σ_i x_i VE_i."""
    if not fracs:
        return None
    total = 0.0
    for el, x in fracs.items():
        ve = _valence_electrons_element(el)
        if ve is None:
            return None
        total += x * ve
    return float(total)


# ── Geometric factors ────────────────────────────────────────────────────────

def _goldschmidt_tolerance(r_a: Optional[float], r_b: Optional[float]
                           ) -> Optional[float]:
    """t = (r_A + r_O) / (√2 · (r_B + r_O)),  r_O = 1.40 Å."""
    if r_a is None or r_b is None or np.isnan(r_a) or np.isnan(r_b):
        return None
    try:
        return float((r_a + _R_O) / (np.sqrt(2) * (r_b + _R_O)))
    except Exception:
        return None


def _octahedral_factor(r_b: Optional[float]) -> Optional[float]:
    """μ = r_B / r_O."""
    if r_b is None or np.isnan(r_b):
        return None
    try:
        return float(r_b / _R_O)
    except Exception:
        return None


# ── RP-specific descriptors ──────────────────────────────────────────────────

def _rp_layer_number(row: pd.Series, formula: str,
                     a_fracs: dict[str, float], b_fracs: dict[str, float]
                     ) -> float:
    """
    RP layer number n for A_{n+1}B_nO_{3n+1}.
    1. Explicit input columns (first non-NaN in _RP_N_COLUMNS).
    2. Inferred from stoichiometry via BOTH
           n = B / (A − B)   and   n = B / (O − 3B)
       requiring mutual agreement (|Δn| ≤ 0.05).  Result is snapped to
       the nearest positive integer; non-physical, disagreeing, or
       non-integer values → NaN (fractional n is not a valid RP member).
    """
    # 1 — explicit columns (validated with the same integer rule as
    #     inferred values: an erroneous input such as 1.5 is rejected)
    for col in _RP_N_COLUMNS:
        if col in row.index and pd.notna(row[col]):
            try:
                value = float(row[col])
            except (TypeError, ValueError):
                continue
            nearest_integer = round(value)
            if nearest_integer >= 1 and abs(value - nearest_integer) <= 0.05:
                return float(nearest_integer)
            continue

    # 2 — infer from stoichiometry
    try:
        comp = Composition(formula)
        A = sum(float(comp[Element(el)]) for el in a_fracs)
        B = sum(float(comp[Element(el)]) for el in b_fracs)
        O = float(comp[Element("O")])
    except Exception:
        return np.nan

    n_from_ab = B / (A - B) if A > B else None
    n_from_o  = B / (O - 3 * B) if O > 3 * B else None

    candidates = [n for n in (n_from_ab, n_from_o) if n is not None and n > 0]
    if not candidates:
        return np.nan
    if len(candidates) == 2 and abs(candidates[0] - candidates[1]) > 0.05:
        return np.nan                                     # inconsistent → flag
    n = candidates[0]
    # RP n is discrete (n = 1, 2, 3, …): snap to the nearest integer if
    # within tolerance, otherwise the formula is not a valid RP member.
    nearest_integer = round(n)
    if nearest_integer >= 1 and abs(n - nearest_integer) <= 0.05:
        return float(nearest_integer)
    return np.nan


def _b_site_mixing_entropy(b_fracs: dict[str, float]) -> Optional[float]:
    """
    Ideal configurational mixing entropy over the B SITE ONLY
    (dimensionless, natural log):  S_mix,B = −Σ_i x_i ln x_i.
    Pure B site → 0 exactly;  Fe₀.₅Co₀.₅ → ln 2 ≈ 0.6931.
    """
    if not b_fracs:
        return None
    if len(b_fracs) == 1:
        return 0.0
    return float(-sum(x * np.log(x) for x in b_fracs.values() if x > 0))


def _b_site_mixing_fraction(b_fracs: dict[str, float]) -> Optional[float]:
    """f_mix = 1 − max_i x_i.   Pure site → 0;  50/50 → 0.5."""
    if not b_fracs:
        return None
    return float(1.0 - max(b_fracs.values()))


# ── Magpie ───────────────────────────────────────────────────────────────────

def _magpie_fp(formula: str) -> dict[str, float]:
    """132-feature Magpie composition fingerprint."""
    try:
        feats = _MAGPIE.featurize(Composition(formula))
        return {f"magpie_fp_{i}": float(v) for i, v in enumerate(feats)}
    except Exception:
        return {f"magpie_fp_{i}": np.nan for i in range(_N_MAGPIE)}


# ── Per-row feature computation ───────────────────────────────────────────────

def _compute_row(row: pd.Series) -> dict:
    """Compute all new features for one CSV row. Returns a flat dict."""
    formula = str(row["formula"])
    a_label = str(row["A_site"])
    b_label = str(row["B_site"])

    # Site fractions from formula (handles single AND mixed sites)
    a_fracs = _site_fractions(formula, a_label)
    b_fracs = _site_fractions(formula, b_label)
    if not a_fracs or not b_fracs:
        which = " & ".join(s for s, f in (("A_site", a_fracs),
                                          ("B_site", b_fracs)) if not f)
        print(f"  WARNING [{row.get('material_id', '?')}] {formula}: "
              f"{which} label does not match formula — descriptors set to NaN")

    # Per-element oxidation states (guesser → charge balance → curated table)
    ox_map = _guess_ox_map(formula)
    # If the guesser resolved NO B-site element (typical for fractional
    # formulas), derive the mean B valence from charge neutrality and
    # assign it to every B element so radii/d-counts use the same value.
    if all(ox_map.get(el) in (None, 0) for el in b_fracs):
        cb = _b_ox_charge_balance(formula, a_fracs, b_fracs, ox_map)
        if cb is not None:
            for el in b_fracs:
                ox_map[el] = cb
    a_ox = _site_ox(a_fracs, ox_map, "A")      # floats — never truncated
    b_ox = _site_ox(b_fracs, ox_map, "B")

    # Site-weighted Shannon radii (+ record of CN actually used)
    r_A, cn_A = _site_radius(a_fracs, ox_map, "A", cn=12)
    r_B, cn_B = _site_radius(b_fracs, ox_map, "B", cn=6)
    # 0 = both radii at the requested CN (A: 12, B: 6); 1 = a fallback,
    # mixed, or unresolved CN was involved.  Use this to filter/flag rows
    # before ML — it is METADATA, not a physical descriptor.
    cn_fallback = 0.0 if (cn_A == 12 and cn_B == 6) else 1.0

    # Composition counts
    try:
        comp      = Composition(formula)
        num_atoms = float(comp.num_atoms)      # float — no information loss
        num_elems = int(len(comp.elements))
    except Exception:
        num_atoms = num_elems = None

    return {
        # ── Group 2 ──────────────────────────────────────────────────────
        "num_atoms":                      num_atoms,
        "num_elements":                   num_elems,
        "B_site_d_electron_count":        _b_site_d_count(b_fracs, ox_map),
        "B_site_ionic_radius":            r_B,
        "A_site_ionic_radius":            r_A,
        "A_site_radius_CN_used":          cn_A,
        "B_site_radius_CN_used":          cn_B,
        "Radius_CN_fallback_flag":        cn_fallback,
        "A_site_electronegativity":       _electronegativity(a_fracs),
        "B_site_electronegativity":       _electronegativity(b_fracs),
        "A_site_oxidation_state":         a_ox,
        "B_site_oxidation_state":         b_ox,
        "B_site_valence_electron_count":  _b_site_valence_electrons(b_fracs),
        "Goldschmidt_tolerance_factor":   _goldschmidt_tolerance(r_A, r_B),
        "Octahedral_factor":              _octahedral_factor(r_B),
        # ── Group 14 ─────────────────────────────────────────────────────
        "RP_layer_number":                _rp_layer_number(row, formula,
                                                           a_fracs, b_fracs),
        "B_site_mixing_entropy":          _b_site_mixing_entropy(b_fracs),
        "B_site_mixing_fraction":         _b_site_mixing_fraction(b_fracs),
        # ── Group 3 ──────────────────────────────────────────────────────
        **_magpie_fp(formula),
    }


# ── Pipeline ─────────────────────────────────────────────────────────────────

_G2_COLS: list[str] = [
    "num_atoms", "num_elements", "B_site_d_electron_count",
    "B_site_ionic_radius", "A_site_ionic_radius",
    "A_site_radius_CN_used", "B_site_radius_CN_used",
    "Radius_CN_fallback_flag",
    "A_site_electronegativity", "B_site_electronegativity",
    "A_site_oxidation_state", "B_site_oxidation_state",
    "B_site_valence_electron_count",
    "Goldschmidt_tolerance_factor", "Octahedral_factor",
]
_G14_COLS: list[str] = [
    "RP_layer_number", "B_site_mixing_entropy", "B_site_mixing_fraction",
]


def build_output(df: pd.DataFrame) -> pd.DataFrame:
    """Add Groups 2, 3, 14 and VASP metadata to *df*. Returns ordered DataFrame."""

    # Validate required Group 1 columns
    required = ["material_id", "formula", "A_site", "B_site", "Anion"]
    missing  = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Input CSV is missing required columns: {missing}")

    # ── Compute all features ──────────────────────────────────────────────
    print(f"Processing {len(df)} rows …")
    records: list[dict] = []
    for i, (_, row) in enumerate(df.iterrows(), 1):
        records.append(_compute_row(row))
        if i % 100 == 0 or i == len(df):
            print(f"  {i}/{len(df)}")
    feat_df = pd.DataFrame(records, index=df.index)

    # ── VASP metadata: pass-through or NaN placeholder ────────────────────
    df = df.copy()
    for col in _VASP_META:
        if col not in df.columns:
            df[col] = np.nan

    # ── Canonical column order ────────────────────────────────────────────
    g1_always   = ["material_id", "formula", "A_site", "B_site", "Anion"]
    g1_optional = ["spacegroup_symbol", "spacegroup_number", "crystal_system"]
    g1_cols = g1_always + [c for c in g1_optional if c in df.columns]

    g3_cols = [f"magpie_fp_{i}" for i in range(_N_MAGPIE)]

    ordered = g1_cols + _G2_COLS + _G14_COLS + _VASP_META + g3_cols

    # Merge: original pass-through columns + computed features
    out = pd.concat([df[g1_cols + _VASP_META], feat_df], axis=1)

    # Append any unrecognised extra columns that were already in df
    extra = [c for c in out.columns if c not in ordered]
    return out[ordered + extra]


# ── Reporting ─────────────────────────────────────────────────────────────────

def _print_summary(df: pd.DataFrame) -> None:
    g1  = [c for c in
           ["material_id","formula","A_site","B_site","Anion",
            "spacegroup_symbol","spacegroup_number","crystal_system"]
           if c in df.columns]
    g2  = [c for c in _G2_COLS  if c in df.columns]
    g14 = [c for c in _G14_COLS if c in df.columns]
    g3  = [c for c in df.columns if c.startswith("magpie_fp_")]

    w = 63
    print(f"\n{'─' * w}")
    print(f"  {'Group':8}  {'Description':28}  {'cols':>4}  {'NaN':>6}")
    print(f"{'─' * w}")
    print(f"  {'G1':8}  {'Identifiers (pass-through)':28}  {len(g1):>4}  {'—':>6}")
    print(f"  {'G2':8}  {'Composition descriptors':28}  {len(g2):>4}  {int(df[g2].isna().sum().sum()):>6}")
    print(f"  {'G14':8}  {'RP-specific':28}  {len(g14):>4}  {int(df[g14].isna().sum().sum()):>6}")
    print(f"  {'VASP':8}  {'Run-settings (placeholders)':28}  {len(_VASP_META):>4}  {'—':>6}")
    print(f"  {'G3':8}  {'Magpie fingerprint':28}  {len(g3):>4}  {int(df[g3].isna().sum().sum()):>6}")
    print(f"{'─' * w}")
    print(f"  {'TOTAL':8}  {'':28}  {len(df.columns):>4}  × {len(df)} rows")
    print(f"{'─' * w}")

    print(f"\n── NaN breakdown (computed columns only) {'─'*22}")
    nan_series = df[g2 + g14 + g3].isna().sum()
    nan_series = nan_series[nan_series > 0]
    if nan_series.empty:
        print("  None — all computed features populated.")
    else:
        for col, n in nan_series.items():
            print(f"  {col:<35} {n:>4} NaN")

    # CN consistency audit — how many rows deviated from the requested CN
    for col, requested in (("A_site_radius_CN_used", 12),
                           ("B_site_radius_CN_used", 6)):
        if col in df.columns:
            deviated = int((df[col].notna() & (df[col] != requested)).sum())
            mixed    = int(df[col].isna().sum())
            if deviated or mixed:
                print(f"  [CN audit] {col}: {deviated} rows used a fallback CN, "
                      f"{mixed} rows NaN/mixed-CN")

    print(f"\n── Group 2 & 14 sample (first 5 rows) {'─'*23}")
    show = [c for c in
            ["material_id", "formula", "A_site", "B_site",
             "B_site_ionic_radius", "A_site_ionic_radius",
             "A_site_oxidation_state", "B_site_oxidation_state",
             "Goldschmidt_tolerance_factor", "Octahedral_factor",
             "RP_layer_number", "B_site_mixing_entropy"]
            if c in df.columns]
    print(df[show].head().to_string(index=False))
    print()


# ── CLI entry point ───────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Script 1 — RP perovskite pre-VASP feature engineering "
                    "(site-weighted, corrected)"
    )
    p.add_argument(
        "--input",  default="1_RP_perovskites_TM_MAG.csv",
        help="Input CSV  (default: 1_RP_perovskites_TM_MAG.csv)",
    )
    p.add_argument(
        "--output", default="2_RP_perovskites_TM_MAG.csv",
        help="Output CSV (default: 2_RP_perovskites_TM_MAG.csv)",
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()

    print(f"Reading : {args.input}")
    df = pd.read_csv(args.input)
    print(f"  Shape : {df.shape}")
    print(f"  Cols  : {list(df.columns)}\n")

    out = build_output(df)

    print(f"\nWriting : {args.output}")
    out.to_csv(args.output, index=False)

    _print_summary(out)
    print("Done.")


if __name__ == "__main__":
    main()
