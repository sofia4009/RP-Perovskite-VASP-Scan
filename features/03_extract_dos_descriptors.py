#!/usr/bin/env python3
"""
03_extract_dos_descriptors.py  (v5.3)
=====================================
Post-DFT descriptor extraction for the RP-oxide pipeline (Script 3).

Reads each finished `dos/` directory and writes one row per material.

Changes in v4  (magnetism block only; descriptors 28-36 untouched) - retained in v5
--------------------------------------------------------------------------------
  * FIXED, data-corrupting: `total_magnetization` was read as
        float(getattr(oc, "total_mag", np.nan) or np.nan)
    and `0.0 or np.nan` is np.nan in Python, so every cell with exactly zero net
    moment was written out as MISSING. On the 198-row DOS sample this voided 17
    rows -- the closed-shell Ni4+/Cu3+/low-spin-Co3+ oxides and compensated
    antiferromagnets, i.e. exactly the non-magnetic subset the descriptor exists
    to contrast against. Dropping "incomplete" rows would have silently deleted
    that whole population from the training set. None (not reported) and 0.0
    (reported as zero) are now distinguished explicitly.
  * ISPIN=1 runs now get total_magnetization = 0.0 rather than NaN: pymatgen
    returns None only because VASP prints no magnetisation line, and the
    physical answer there is exactly zero.
  * New column `total_magnetization_available` (1/0) so downstream code filters
    on a flag instead of guessing what a NaN means.
  * The PDOS fallback now emits the FULL magnetism key set instead of only
    `B_magnetic_moment`, so B_mag_abs_mean / B_mag_max / B_mag_spread no longer
    vanish from the row when the OUTCAR is missing.
  * New `B_mag_abs_from_pdos` = mean of |m_i| over B sites, the AFM-safe partner
    of `B_mag_from_pdos`; it is what the fallback now puts in `B_mag_abs_mean`
    (abs of a signed mean is not AFM-safe, so the old fallback could not fill it).
  * OUTCAR/vasprun.xml ion-count mismatch now raises a named error instead of
    an opaque IndexError.
  No column was renamed or removed, so existing merges and analysis scripts keep
  working; re-running v4 over the same DOS directories is a drop-in replacement.

Descriptor map (numbering from the project feature list)
--------------------------------------------------------
    band gap        band_gap, band_gap_up/down, spin_gap_difference,
                    vbm, cbm, is_metal, is_half_metal, is_direct_gap
    28  d-band centre (occupied)     d_band_centre_occ_vs_Ef
    29  d-band width                 d_band_width_occ, d_band_width_full
    30  d-band filling               d_band_filling_electrons   <- electrons / B atom
                                     occupied_d_fraction        <- same thing as a 0-1 fraction
    31  total DOS at E_F             total_DOS_at_EF_per_atom  <- use this for ML
                                     total_DOS_at_EF           <- per cell, diagnostic only
    32  B-site d DOS at E_F          B_d_DOS_at_EF
    33  O-p DOS at E_F               O_p_DOS_at_EF
    34  d-p PDOS overlap             d_p_DOS_overlap_cosine, d_p_DOS_overlap_integral
                                     (energy-space overlap metric -- see (7))
    35  e_g occupancy                global_eg_occupancy
    36  t_2g occupancy               global_t2g_occupancy
    37  B-site magnetic moment       B_magnetic_moment  (signed mean)
                                     B_mag_abs_mean     <- USE THIS ONE FOR ML, see (5)

    also: charge_transfer_energy (d - O 2p), O_2p_band_centre_vs_Ef (PDOS_USER method),
          O_2p_band_centre_occ_vs_Ef, O_2p_band_width_occ,
          d_band_centre_unocc_vs_Ef, d_band_width_unocc, spin_polarisation_at_EF,
          eg_t2g_ratio, is_spin_polarised

QC columns -- filter on these rather than inferring from NaN
------------------------------------------------------------
    pdos_complete             all 5 lm-resolved d channels present on every B site
    projection_complete       O p projection present on every O site
    magnetization_available   OUTCAR per-ion magnetisation table was read (else PDOS
                              fallback)
    total_magnetization_available
                              the cell total was reported (or is exactly zero by
                              construction on an ISPIN=1 run). 0 with a NaN total
                              means genuinely unknown -- NEVER read a NaN here as
                              "non-magnetic", and never read a 0.0 as missing
    bandgap_available         eigenvalue gap was parsed
    d_weight_missing_fraction fraction of total d weight falling OUTSIDE --d-window
                              (continuous: 0.00 = window captures the whole manifold)
    octa_frame_ok             B-O bonds within --axis-tol of the Cartesian axes
    converged_electronic      VASP electronic convergence

O-2p target convention
----------------------
    `O_2p_band_centre_vs_Ef` exactly follows the established
    `o2p_scan_all_updated.py` / PDOS_USER convention: sum[(E-E_F)DOS]/sum[DOS]
    over the FULL available O-p spectrum, using a discrete sum and DOS > 1e-8.
    `O_2p_band_centre_occ_vs_Ef` is a separate occupied-only trapezoidal moment.

    NOTE FOR WRITE-UP: the full-spectrum convention is NOT the occupied-band-centre
    definition used in most catalysis papers (Lee 2011, Grimaud 2013), which integrate
    the valence manifold only. It is kept as the headline column because it is what
    generated the existing dataset, and switching mid-project would silently break
    comparability with previous results. State the definition explicitly in any thesis
    chapter or paper; do not call it "the O 2p band centre" without qualification.

Data sources per directory:
    vasprun.xml   lm-projected DOS (LORBIT = 11) + eigenvalues     [primary]
    OUTCAR        per-ion magnetisation table (s/p/d/tot)          [primary for 37]
    PROCAR        occupancy-weighted band projections              [fallback, 35/36 only]

Definitions and conventions
---------------------------
(1) FILLING, IN ELECTRONS.  `d_band_filling_electrons` is the integrated occupied
    d DOS per B atom -- i.e. n_d = int_{-inf}^{E_F} rho_d(E) dE, the quantity the
    catalysis literature means by "d-band filling" (values ~4-8 e for 3d TMs).
    `occupied_d_fraction` is the same integral divided by the total d weight in
    the window, giving 0-1. They are different quantities; do not mix them up in
    a feature table. The continuous column `d_weight_missing_fraction` reports what
    fraction of the total d weight falls OUTSIDE --d-window (0.00 = nothing clipped).

(2) FRAME.  VASP projects onto real spherical harmonics in the GLOBAL Cartesian
    frame, so t2g = dxy+dyz+dxz and eg = dz2+dx2-y2 hold only when the B-O bonds
    lie along x/y/z. Hence the `global_` prefix on 35/36 -- they are *global-frame*
    occupancies, not local-octahedron ones. `octa_frame_ok` = 0 marks structures
    with tilted octahedra where the two manifolds mix. Everything built from the
    whole d spectrum (28-32, 34) is rotation-invariant and stays valid there.

(3) DOS AT E_F.  With ISMEAR = -5 the DOS is spiky and a point value at E_F is
    noise, so 31-33 are means over E_F +/- `--ef-window` (default 0.2 eV; the value
    used is written into every row). For gapped systems they are ~0 by construction
    and carry no information -- filter on `is_metal` before using them as features.

(4) OCCUPANCIES ARE NOT FORMAL COUNTS.  PAW-sphere integration picks up covalent
    O 2p weight inside the TM sphere and inflates the numbers. These are good
    *relative* descriptors, not absolute Suntivich-style e_g fillings.

(5) MAGNETIC MOMENT.  `B_magnetic_moment` is the signed mean over B sites and is
    descriptor 37 as defined. It collapses to ~0 for antiferromagnetic ordering,
    which destroys the information. `B_mag_abs_mean` is the AFM-safe magnitude and
    is the column to feed the model. `B_mag_spread` > 0 flags inequivalent B sites
    (real in RP phases: inner vs outer perovskite layers).

    A moment of ZERO IS A MEASUREMENT, not a failed one. Non-magnetic d6 low-spin
    and d8 square-planar B sites are a chemically distinct and physically real
    class in this dataset. Filter on `magnetization_available` /
    `total_magnetization_available`, never on `.notna()` -- a dropna() over the
    magnetism columns removes the non-magnetic materials preferentially and
    biases every model trained afterwards.

(6) WINDOW DEPENDENCE.  29, 30 (fraction), and 34 depend on `--d-window`
    (default E_F-10 .. E_F+5 eV). Keep it fixed across the dataset or the features
    are not comparable. It is recorded in every output row, and
    `d_weight_missing_fraction` says how much d weight the window is throwing away.

(7) DESCRIPTOR 34 IS AN ENERGY-SPACE OVERLAP METRIC, NOT A HYBRIDISATION STRENGTH.
    int rho_d(E) rho_p(E) dE measures how far the d and O 2p manifolds coincide in
    ENERGY. It cannot distinguish bonding from antibonding mixing and it is not a
    hopping integral. Describe it in writing as a "PDOS overlap descriptor", never
    as a measure of covalency or hybridisation strength. (For a real coupling
    strength you would need COHP/COOP, e.g. LOBSTER.) Same class of caveat as
    `charge_transfer_energy`, which is a band-centre SEPARATION, not the
    many-body Zaanen-Sawatzky-Allen Delta.

(8) METALLICITY.  `is_metal` uses `--metal-tol` (default 0.02 eV), not zero: SCAN
    gaps carry a few meV of numerical noise and a 3 meV "gap" is not physical.

Usage
-----
    # Script 3 consumes SCRIPT 2's outputs (3_* and 4_sample) and writes the
    # NEXT generation (4_* and 5_sample). Pointing --out at 3_* or 4_sample
    # would overwrite Script 2's own output with a Script 3 table - the run
    # would succeed and destroy the wrong file, so the pairing matters.
    #
    # 1) always dry-run first and read the report:
    python features/03_extract_dos_descriptors.py \
        --root /path/to/dft_calculations \
        --pattern "**/dos" \
        --master 3_RP_perovskites_TM_MAG.csv \
        --out    4_RP_perovskites_TM_MAG.csv \
        --master 4_sample.csv \
        --out    5_sample.csv \
        --dry-run

    # 2) then the real run (same command, without --dry-run):
    python features/03_extract_dos_descriptors.py \
        --root /path/to/dft_calculations \
        --pattern "**/dos" \
        --master 3_RP_perovskites_TM_MAG.csv \
        --out    4_RP_perovskites_TM_MAG.csv \
        --master 4_sample.csv \
        --out    5_sample.csv

Incremental / resumable behaviour  (v5.3)
------------------------------------------
Safe to rerun after --root changes - old DOS folders removed, a new batch
added, or --root holding only a subset of everything ever calculated.

- Each --out file is read first and is the HISTORICAL BASE TRUTH for that
  file. Every row already there survives, even if its DOS folder is gone.
- Each paired --master is AUTHORITATIVE for upstream (Script 1/2) columns:
  missing master rows are appended, and master-owned columns are refreshed
  on existing rows, so a corrected upstream value replaces the stale copy
  sitting in an old Script-3 output. Script-3-owned columns are never
  overwritten by the master, and manual/unknown columns are never touched.
- Column ownership is EXPLICIT (SCRIPT3_OWNED_COLUMNS). It is never inferred
  as "not in the master" - that would classify manual-review columns, ML
  inclusion flags and audit notes as script-managed and wipe them on a
  failed retry.
- Before a fresh successful result is written, every Script-3-owned column
  of that row is cleared first, so a partial result cannot leave a previous
  generation's band_gap / O-2p / d-band values sitting beside it.
- A PROCAR fallback is status="partial", never "ok": it stays eligible for
  retry and upgrades itself automatically once a readable vasprun.xml
  appears. An electronically unconverged run is also "partial" and carries
  dos_quality_status="UNCONVERGED", so it cannot silently enter the ML set.
- A failed refresh NEVER destroys a fully complete row. The old values stay
  and the attempt is recorded out-of-band in latest_dos_attempt_status /
  _error / _timestamp. A partial result never downgrades a complete row.
- Source-file signatures (size:mtime_ns for vasprun.xml, OUTCAR, PROCAR) are
  stored per row, so a corrected/rerun calculation is detected and reparsed
  even when status, settings and version are unchanged.
- Completeness is an explicit level (dos_completeness), not a guess:
  FULL, DOS_COMPLETE_GAP_MISSING, PROJECTION_INCOMPLETE, PDOS_INCOMPLETE,
  UNCONVERGED, PROCAR_PARTIAL, B_SITE_MISMATCH, B_SITE_STALE. Only FULL is
  status="ok" - a vasprun.xml that merely parses is not automatically a
  complete descriptor set, and a B_site label that only partially matches
  the cell is never FULL however clean the DOS is.
- THE CENTRAL RULE: a historical descriptor may be preserved after a
  TECHNICAL failure, but it may never stay marked current once the
  SCIENTIFIC definition of the B sublattice has changed. So:
    * B_site changed and the folder is present -> reparse.
    * B_site changed and the folder is GONE -> the numbers are kept, but the
      row becomes status="partial", dos_completeness="B_SITE_STALE",
      descriptor_current_for_master=0 and descriptor_stale_reason=
      "B_SITE_CHANGED_SOURCE_UNAVAILABLE:<old>-><new>". It can no longer be
      mistaken for a usable current row.
    * B_site changed and only a PARTIAL new result exists -> the partial
      result WINS. No-downgrade protection applies to a worse read of the
      same definition, never across a change of definition.
- THREE SEPARATE PIECES OF PROVENANCE, deliberately not merged:
    * b_site_hint_used           - the B-site definition the STORED
                                   descriptors were computed with.
    * master_b_site_hint_current - the current master definition already
                                   acknowledged. Without this an invalidated
                                   row compares its old hint against the new
                                   master forever and is re-invalidated (and
                                   rewritten) on every run.
    * latest_attempt_*           - the exact inputs (three file signatures,
                                   B-site hint, version, settings) of the
                                   most recent attempt. An unchanged broken
                                   calculation is therefore never re-read;
                                   it is retried only when one of those
                                   inputs actually changes, or --overwrite.
- IDEMPOTENCY: a second run with unchanged masters, DOS files, settings and
  version reparses nothing and rewrites nothing - including rows that are
  failed, partial, or B_SITE_STALE, and including materials with no B_site
  label at all (a blank hint is a valid value, not a missing record).
- MIGRATION FROM v4: v4 outputs have no b_site_hint_used. Read naively that
  looks like "computed with no B-site definition", so the first v5 run would
  call the whole historical batch a B-site change and mark it B_SITE_STALE /
  not-current - keeping every number while disqualifying all of it from the
  ML filter. Instead the definition is reconstructed from B_elements_used
  (what the descriptors were actually projected onto), dos_completeness is
  classified from the QC flags already present, and the row is flagged
  legacy_b_site_provenance_inferred=1 so the reconstruction stays visible.
  Migrated rows are explicitly NOT treated as unchanged, so the formatting-
  restoration pass cannot put the blank pre-migration cells back.

  LEGACY DESCRIPTOR COMPATIBILITY - a decision you should make consciously.
  Migrated rows keep numbers produced by the v4 extractor and are stamped
  legacy_descriptor_compatibility="UNVERIFIED". Comparing v4 and v5 function
  by function: the DOS, d-band, O-2p, overlap, charge-transfer, occupancy and
  magnetism blocks are byte-identical, so those columns are directly
  comparable. The octahedral-frame columns are NOT: v4 used a 2.8 A cutoff
  over every neighbour, v5 uses the six nearest inside 2.7 A and additionally
  requires a complete BO6. So octa_max_axis_dev_deg / octa_n_bonds /
  octa_frame_ok mix two conventions across migrated and fresh rows.
    - If you only use the DOS block downstream, migrated rows are safe as-is.
    - If octa_* matters, either exclude legacy rows, or re-run those
      materials once their DOS folders are available again.
  Migrated rows are therefore stamped legacy_descriptor_compatibility=
  "DOS_BLOCK_COMPATIBLE_OCTA_LEGACY" - naming what is and is not comparable,
  rather than a vague "UNVERIFIED" that says nothing actionable.
- A row is only a MIGRATION CANDIDATE when it has no state_schema_version at
  all. A blank b_site_hint_used is not sufficient evidence of age: a fresh v5
  row run without an authoritative master B_site legitimately has one, and
  migrating it would relabel this run's own output as v4 history.
- Only VASPRUN_DOS may ever reach FULL. A blank or unrecognised
  descriptor_source becomes UNKNOWN_SOURCE/partial rather than inheriting a
  FULL verdict from QC flags whose provenance cannot be vouched for.
- A B-site change is only ever inferred from an AUTHORITATIVE label: running
  without --master, or against a master with a blank B_site, means "no new
  definition", never "the definition changed to nothing".
- TWO VERSIONS, on purpose: SCRIPT3_DESCRIPTOR_VERSION gates reparsing (bump
  it only when the physics changes), SCRIPT3_STATE_SCHEMA_VERSION records the
  bookkeeping format. Merging them would make every provenance tweak reparse
  every DOS run on the cluster.

DOWNSTREAM FILTER for the final full-DOS ML set - currency alone is NOT
enough, since PROCAR_PARTIAL / UNCONVERGED / DOS_COMPLETE_GAP_MISSING rows
are legitimately "current" yet incomplete:

    mask = (df["status"].eq("ok")
            & df["descriptor_source"].eq("VASPRUN_DOS")
            & df["dos_completeness"].eq("FULL")
            & pd.to_numeric(df["descriptor_current_for_master"],
                            errors="coerce").eq(1))

  Migrated v4 rows PASS this mask by design - their DOS block is numerically
  identical to v5. Their octahedral columns are not, so if octa_frame_ok /
  octa_max_axis_dev_deg / octa_n_bonds are model inputs, additionally drop
  them for those rows:
      legacy = pd.to_numeric(df["legacy_b_site_provenance_inferred"],
                             errors="coerce").eq(1)
      df.loc[legacy, ["octa_frame_ok", "octa_max_axis_dev_deg",
                      "octa_n_bonds", "octa_frame_complete"]] = np.nan
  For strict single-generation reproducibility instead, add:
      & df["descriptor_extractor_version"].eq(SCRIPT3_DESCRIPTOR_VERSION)
- A row is skipped only when ALL hold: status=="ok",
  descriptor_source=="VASPRUN_DOS", dos_completeness=="FULL" with its QC
  flags (pdos_complete, projection_complete, bandgap_available,
  converged_electronic) all 1, matching descriptor_extractor_version,
  matching stored settings (d_window_lo/hi, ef_window, metal_tol,
  axis_tol_used, b_elements_config, id_regex_used), matching source
  signatures, AND a b_site_hint_used matching the current master's B_site.
- B sites come from the master's B_site label ('Fe', 'Fe;Co', 'Fe/Co',
  'Fe,Co' all parse). The hint used is stored in b_site_hint_used, so
  CHANGING the master's B_site invalidates the row and forces a reparse -
  otherwise B-projected descriptors would silently describe the wrong
  sublattice. A hint only partially present in the cell is recorded as
  B_site_hint_status=PARTIAL_MATCH with B_site_hint_missing rather than
  being accepted as a clean authoritative match. Two masters disagreeing
  about a material's B_site stop the run.
- For a master-backed pair, the CURRENT master defines the scope: a
  historical output-only row (no longer in the master) is preserved but
  never reparsed or rewritten. Script-3-owned columns are never inherited
  from a master, so a stale upstream placeholder cannot masquerade as an
  extracted value.
- The PROCAR fallback loads geometry from dos/POSCAR, dos/CONTCAR or
  optimization/CONTCAR when vasprun.xml is missing or unreadable, so it
  works in exactly the case it exists for.
- Each required DOS folder is parsed ONCE per run and the result is shared
  by every master/out pair that needs it.
- --dry-run parses and merges in memory, prints the full per-pair report,
  and writes/backs up/changes nothing.
- Writes are atomic (temp file + os.replace) after a timestamped backup, and
  existing permission bits are preserved. Duplicate DOS folders or duplicate
  material_id values stop the run with a clear error.

Use --overwrite to force a reparse attempt of every row (still protected
against destructive failure).

Requires: pymatgen, numpy, pandas.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import stat
import sys
import tempfile
import traceback
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from pymatgen.core import Structure
from pymatgen.electronic_structure.core import Orbital, OrbitalType, Spin
from pymatgen.io.vasp.outputs import Outcar, Vasprun

warnings.filterwarnings("ignore", category=UserWarning)

T2G = (Orbital.dxy, Orbital.dyz, Orbital.dxz)
EG = (Orbital.dz2, Orbital.dx2)
DEFAULT_B = ("Fe", "Mn", "Co", "Ni", "Cu")
DOS_THRESHOLD = 1e-8

# Bump this whenever process_directory()'s descriptor logic changes in a way
# that would give different numbers for the same DOS run + settings. Rows
# stamped with an older version are treated as stale and reparsed on the
# next run (see row_is_up_to_date). v4 in the module docstring above maps to
# "4.0.0" here.
SCRIPT3_DESCRIPTOR_VERSION = "5.2.0"

# Bookkeeping/persistence schema version. Deliberately SEPARATE from the
# descriptor version: changing how provenance is stored in the CSV must not
# invalidate a single physically-computed number. Bumping the descriptor
# version reparses every DOS run on the cluster; bumping this one does not.
SCRIPT3_STATE_SCHEMA_VERSION = "5.5.0"

# --------------------------------------------------------------------------
# Column ownership. This is the single source of truth for "which columns may
# this script create, overwrite or clear?".
#
# Ownership must be EXPLICIT. Inferring it as "any column not in the master"
# is wrong: that sweeps in manual-review columns, ML inclusion flags, audit
# notes and downstream provenance, and then a failed retry silently wipes
# them. Anything not listed here is either master-owned (refreshed from the
# current master) or manual/unknown (never touched).
# --------------------------------------------------------------------------
SCRIPT3_OWNED_COLUMNS = {
    # --- band structure ---
    "band_gap", "band_gap_up", "band_gap_down", "spin_gap_difference",
    "vbm", "cbm", "is_metal", "is_half_metal", "is_direct_gap",
    # --- d band ---
    "d_band_centre_occ_vs_Ef", "d_band_centre_full_vs_Ef",
    "d_band_centre_unocc_vs_Ef", "d_band_width_occ", "d_band_width_full",
    "d_band_width_unocc", "d_band_filling_electrons", "occupied_d_fraction",
    "d_states_total_window", "d_states_unocc_window",
    "d_weight_missing_fraction",
    # --- DOS at E_F ---
    "total_DOS_at_EF", "total_DOS_at_EF_per_atom", "B_d_DOS_at_EF",
    "O_p_DOS_at_EF", "d_fraction_at_EF", "spin_polarisation_at_EF",
    "spin_polarisation_at_EF_B_d",
    # --- d-p overlap ---
    "d_p_DOS_overlap_cosine", "d_p_DOS_overlap_integral",
    "d_p_DOS_overlap_cosine_occ", "d_p_DOS_overlap_integral_occ",
    # --- O 2p / charge transfer ---
    "O_2p_band_centre_vs_Ef", "O_2p_band_centre_occ_vs_Ef",
    "O_2p_band_width_occ", "O_2p_centre_method", "charge_transfer_energy",
    "charge_transfer_energy_occ", "charge_transfer_energy_full",
    # --- orbital occupancies ---
    "global_eg_occupancy", "global_t2g_occupancy", "global_eg_occ_up",
    "global_eg_occ_down", "global_t2g_occ_up", "global_t2g_occ_down",
    "d_occupancy_total", "eg_t2g_ratio",
    # --- magnetism ---
    "B_magnetic_moment", "B_mag_abs_mean", "B_mag_d_only", "B_mag_max",
    "B_mag_spread", "B_mag_from_pdos", "B_mag_abs_from_pdos",
    "B_mag_max_from_pdos", "B_mag_spread_from_pdos", "total_magnetization",
    "total_magnetization_available", "magnetization_available", "mag_source",
    # --- QC, sources, provenance ---
    "pdos_complete", "projection_complete", "bandgap_available",
    "converged_electronic", "dos_quality_status", "octa_frame_ok",
    "octa_max_axis_dev_deg", "octa_n_bonds", "spectra_source",
    "descriptor_source", "calculation_folder", "dos_dir", "id_regex_matched",
    "B_elements_used", "b_elements_fallback", "b_site_source", "n_B_sites",
    "dos_completeness", "b_site_hint_used", "B_site_hint_status",
    "B_site_hint_missing", "descriptor_current_for_master",
    "descriptor_stale_reason", "octa_frame_complete", "octa_n_bonds_expected",
    # Three DISTINCT provenance concepts, deliberately not merged:
    #   b_site_hint_used           -> definition the stored descriptors used
    #   master_b_site_hint_current -> current master definition already seen
    #   latest_attempt_*           -> exact inputs of the most recent attempt
    "master_b_site_hint_current",
    "latest_attempt_vasprun_signature", "latest_attempt_outcar_signature",
    "latest_attempt_procar_signature", "latest_attempt_b_site_hint",
    "latest_attempt_descriptor_version", "latest_attempt_settings_signature",
    "state_schema_version", "b_site_hint_authoritative",
    "legacy_b_site_provenance_inferred", "legacy_descriptor_compatibility",
    "legacy_descriptor_compatibility_basis", "b_site_fallback_reason",
    "n_O_sites", "n_atoms", "nelect", "efermi", "is_spin_polarised",
    "dos_emin_vs_Ef", "dos_emax_vs_Ef", "dos_npoints",
    # --- source-file signatures (changed-calculation detection) ---
    "vasprun_signature", "outcar_signature", "procar_signature",
    # --- last-attempt bookkeeping (set when a refresh fails on a valid row) ---
    "latest_dos_attempt_status", "latest_dos_attempt_error",
    "latest_dos_attempt_timestamp",
    # --- status, settings and version ---
    "status", "error", "descriptor_extractor_version",
    "d_window_lo", "d_window_hi", "ef_window", "metal_tol", "axis_tol_used",
    "b_elements_config", "id_regex_used",
}

# Columns that hold text; cleared to "" rather than NaN.
TEXT_LIKE_COLUMNS_SCRIPT3 = {
    "calculation_folder", "dos_dir", "status", "error", "mag_source",
    "spectra_source", "descriptor_source", "O_2p_centre_method",
    "B_elements_used", "b_site_source", "dos_quality_status",
    "dos_completeness", "b_site_hint_used", "B_site_hint_status",
    "B_site_hint_missing",
    "vasprun_signature", "outcar_signature", "procar_signature",
    "latest_dos_attempt_status", "latest_dos_attempt_error",
    "latest_dos_attempt_timestamp", "b_elements_config", "id_regex_used",
    "descriptor_stale_reason", "master_b_site_hint_current",
    "latest_attempt_vasprun_signature", "latest_attempt_outcar_signature",
    "latest_attempt_procar_signature", "latest_attempt_b_site_hint",
    "latest_attempt_descriptor_version", "latest_attempt_settings_signature",
    "state_schema_version", "legacy_descriptor_compatibility",
    "legacy_descriptor_compatibility_basis", "b_site_fallback_reason",
}

# A row only counts as fully complete (and therefore skippable) when the full
# VASPRUN DOS descriptor set was extracted. PROCAR fallbacks are "partial".
FULL_DESCRIPTOR_SOURCE = "VASPRUN_DOS"

integrate = np.trapezoid if hasattr(np, "trapezoid") else np.trapz


# ==========================================================================
# Spectral primitives
# ==========================================================================
def _clip(dens) -> np.ndarray:
    """Tetrahedron + Bloechl correction can emit small negative densities."""
    return np.clip(np.asarray(dens, dtype=float), 0.0, None)


def integrate_to_efermi(energies, dens, efermi: float, emin: float | None = None) -> float:
    """
    Integral of a DOS channel up to E_F, with linear interpolation of rho at E_F
    so the result does not jump with the NEDOS grid. `emin` optionally bounds the
    lower limit (default: the full grid).
    """
    energies = np.asarray(energies, dtype=float)
    dens = _clip(dens)
    if emin is not None:
        m = energies >= emin
        energies, dens = energies[m], dens[m]
    if energies.size < 2 or efermi <= energies[0]:
        return 0.0
    if efermi >= energies[-1]:
        return float(integrate(dens, energies))

    idx = int(np.searchsorted(energies, efermi))
    total = float(integrate(dens[:idx], energies[:idx])) if idx >= 2 else 0.0
    e0, e1 = energies[idx - 1], energies[idx]
    d0, d1 = dens[idx - 1], dens[idx]
    d_ef = d0 + (efermi - e0) / (e1 - e0) * (d1 - d0)
    return float(total + 0.5 * (d0 + d_ef) * (efermi - e0))


def reference_band_center(energies, dens, efermi: float,
                          threshold: float = DOS_THRESHOLD) -> float:
    """
    Discrete DOS-weighted band centre used by the established PDOS_USER/O2p workflow:

        sum[(E-E_F) rho(E)] / sum[rho(E)]

    It intentionally uses the full available energy grid (occupied + unoccupied),
    a pointwise sum rather than trapezoidal integration, and ignores points whose
    DOS is <= ``threshold``. This reproduces ``o2p_scan_all_updated.py`` exactly.
    """
    energies = np.asarray(energies, dtype=float) - float(efermi)
    dens = _clip(dens)
    mask = dens > threshold
    if not np.any(mask):
        return np.nan
    den = float(np.sum(dens[mask]))
    if abs(den) <= 1e-12:
        return np.nan
    return float(np.sum(energies[mask] * dens[mask]) / den)


def band_moments(energies, dens, efermi: float, emin: float, emax: float):
    """
    Returns (centre_vs_Ef, rms_width, norm) over [emin, emax]:
        centre = <E> - E_F                [eV]
        width  = sqrt(<(E - <E>)^2>)      [eV]   2nd central moment, not max-min
        norm   = int rho dE               [states]
    """
    energies = np.asarray(energies, dtype=float)
    dens = _clip(dens)
    m = (energies >= emin) & (energies <= emax)
    if m.sum() < 3:
        return np.nan, np.nan, np.nan
    e, d = energies[m], dens[m]
    norm = float(integrate(d, e))
    if norm <= 1e-8:
        return np.nan, np.nan, norm
    centre = float(integrate(e * d, e)) / norm
    var = float(integrate((e - centre) ** 2 * d, e)) / norm
    return centre - efermi, float(np.sqrt(max(var, 0.0))), norm


def dos_near(energies, dens, e0: float, half: float) -> float:
    """Mean density in [e0-half, e0+half]. Stable estimator for a spiky tetrahedron DOS."""
    energies = np.asarray(energies, dtype=float)
    dens = _clip(dens)
    m = (energies >= e0 - half) & (energies <= e0 + half)
    if m.sum() < 2:
        return float(np.interp(e0, energies, dens))
    return float(integrate(dens[m], energies[m]) / (energies[m][-1] - energies[m][0]))


def spectrum_overlap(energies, rho_a, rho_b, emin: float, emax: float):
    """
    Descriptor 34 in two flavours over [emin, emax]:
      cosine   = int(rho_a rho_b) / sqrt(int rho_a^2 * int rho_b^2)   in [0, 1]
                 scale-free *shape* overlap -> the ML-safe one.
      integral = int(rho_a rho_b) dE   [states^2/eV]   unnormalised.
    A PDOS proxy for hybridisation; it cannot distinguish bonding from antibonding.
    """
    energies = np.asarray(energies, dtype=float)
    a, b = _clip(rho_a), _clip(rho_b)
    m = (energies >= emin) & (energies <= emax)
    if m.sum() < 3:
        return np.nan, np.nan
    e, a, b = energies[m], a[m], b[m]
    inner = float(integrate(a * b, e))
    na, nb = float(integrate(a * a, e)), float(integrate(b * b, e))
    if na <= 1e-12 or nb <= 1e-12:
        return np.nan, inner
    return inner / float(np.sqrt(na * nb)), inner


def spin_polarisation(n_up: float, n_dn: float) -> float:
    """P = (N_up - N_dn) / (N_up + N_dn) at E_F.  +/-1 => half-metallic."""
    tot = n_up + n_dn
    return float((n_up - n_dn) / tot) if tot > 1e-8 else np.nan


def bond_axis_deviation(structure, b_indices, cutoff: float = 2.7,
                        n_bonds_per_site: int = 6):
    """Worst angle (deg) between any BO6 B-O bond and the nearest Cartesian axis.

    Only the `n_bonds_per_site` NEAREST oxygens around each B site are used -
    i.e. the six bonds that actually define the BO6 octahedron, matching the
    first-neighbour definition the structural pipeline uses. Averaging over
    every O inside a broad radius instead (the pre-v5 behaviour) let a
    seventh oxygen or a next-coordination-shell contact dominate `worst` and
    falsely mark an otherwise axis-aligned octahedron as a bad orbital frame,
    which silently invalidates the t2g/eg decomposition for that row.

    `cutoff` is the maximum accepted B-O bond length AND the search radius;
    within it the selection is by distance rank. It defaults to 2.7 A to match
    Script 2's --max-bo-distance, so both scripts agree on which bonds make up
    the octahedron (the pre-v5.1 value of 2.8 A could admit a sixth oxygen that
    Script 2 rejects, giving the two pipelines different BO6 definitions).
    Sites with fewer than n_bonds_per_site oxygens inside `cutoff`
    contribute whatever bonds they do have (and the caller sees the lower
    octa_n_bonds count).
    """
    worst, nbonds = 0.0, 0
    axes = np.eye(3)
    for i in b_indices:
        site = structure[i]
        oxygens = [nb for nb in structure.get_neighbors(site, r=cutoff)
                   if nb.specie.symbol == "O"]
        # rank by true bond length, keep the octahedral first shell only
        oxygens.sort(key=lambda nb: float(np.linalg.norm(nb.coords - site.coords)))
        for nb in oxygens[:n_bonds_per_site]:
            v = nb.coords - site.coords
            n = np.linalg.norm(v)
            if n < 1e-6:
                continue
            cos_max = float(np.max(np.abs(axes @ (v / n))))
            worst = max(worst, float(np.degrees(np.arccos(np.clip(cos_max, -1.0, 1.0)))))
            nbonds += 1
    return worst, nbonds


# ==========================================================================
# Band gap
# ==========================================================================
def band_gap_from_vasprun(vr: Vasprun, cdos, spin_pol: bool, metal_tol: float = 0.02) -> dict:
    """
    `metal_tol` (eV): gaps below this count as metallic. Default 0.02 eV, not 1e-3 --
    SCAN gaps carry a few meV of numerical noise, so a sub-10-meV "gap" is not real.
    """
    # Every band-gap read is optional. vr.eigenvalue_band_properties used to sit
    # OUTSIDE the try, so a run without usable eigenvalue data raised straight out
    # of descriptors_from_vasprun() and discarded a perfectly good d-band, O-2p and
    # overlap block (and then fell back to PROCAR). The DOS_COMPLETE_GAP_MISSING
    # state exists precisely so that cannot happen.
    out = {"band_gap": np.nan, "band_gap_up": np.nan, "band_gap_down": np.nan,
           "spin_gap_difference": np.nan, "vbm": np.nan, "cbm": np.nan,
           "is_metal": np.nan, "is_half_metal": -1, "is_direct_gap": np.nan,
           "metal_tol": float(metal_tol), "bandgap_available": 0}
    try:
        gap, cbm, vbm, is_direct = vr.eigenvalue_band_properties
        out.update({"band_gap": float(gap), "is_direct_gap": int(bool(is_direct)),
                    "vbm": float(vbm), "cbm": float(cbm),
                    "is_metal": int(gap <= metal_tol), "bandgap_available": 1})
    except Exception:  # noqa: BLE001
        return out
    try:
        gu = float(cdos.get_gap(spin=Spin.up))
        gd = float(cdos.get_gap(spin=Spin.down)) if spin_pol else np.nan
        out["band_gap_up"] = gu
        out["band_gap_down"] = gd
        out["spin_gap_difference"] = float(gu - gd) if spin_pol else np.nan
        out["is_half_metal"] = int(spin_pol and (gu > metal_tol) != (gd > metal_tol))
    except Exception:  # noqa: BLE001
        # Spin-resolved gaps are a bonus; the total gap above is still valid.
        out["band_gap_up"] = out["band_gap_down"] = out["spin_gap_difference"] = np.nan
        out["is_half_metal"] = -1
    return out


# ==========================================================================
# Spectral descriptors 28-36 from a CompleteDos
# ==========================================================================
def _spin_sum(d: dict) -> np.ndarray:
    return np.sum([np.asarray(v, dtype=float) for v in d.values()], axis=0)


def descriptors_from_cdos(cdos, spin_pol: bool, b_idx: list[int], o_idx: list[int],
                          d_window: tuple[float, float], ef_window: float) -> dict:
    energies = np.asarray(cdos.energies, dtype=float)
    efermi = float(cdos.efermi)
    structure = cdos.structure
    n_b, n_o, n_at = len(b_idx), len(o_idx), len(structure)
    emin, emax = efermi + d_window[0], efermi + d_window[1]

    out: dict = {"efermi": efermi, "d_window_lo": d_window[0], "d_window_hi": d_window[1],
                 "ef_window": ef_window, "is_spin_polarised": int(spin_pol)}
    spins = (Spin.up, Spin.down) if spin_pol else (Spin.up,)

    # ---- spectra: B-d per B atom, O-p per O atom, total per cell (spin-resolved) ----
    rho_d_s = {s: np.zeros_like(energies) for s in spins}
    rho_p_s = {s: np.zeros_like(energies) for s in spins}
    o_p_complete = True
    for i in b_idx:
        spd = cdos.get_site_spd_dos(structure[i])
        if OrbitalType.d in spd:
            for s in spins:
                rho_d_s[s] += np.asarray(spd[OrbitalType.d].densities[s], dtype=float)
    for i in o_idx:
        spd = cdos.get_site_spd_dos(structure[i])
        if OrbitalType.p in spd:
            for s in spins:
                rho_p_s[s] += np.asarray(spd[OrbitalType.p].densities[s], dtype=float)
        else:
            o_p_complete = False
    for s in spins:
        rho_d_s[s] /= max(n_b, 1)
        if n_o:
            rho_p_s[s] /= n_o

    rho_d = _spin_sum(rho_d_s)
    rho_p = _spin_sum(rho_p_s)
    rho_tot_s = {s: np.asarray(cdos.densities[s], dtype=float) for s in spins}
    rho_tot = _spin_sum(rho_tot_s)

    # ---- 28 / 29: d-band centre and width -----------------------------------
    c_occ, w_occ, n_occ_win = band_moments(energies, rho_d, efermi, emin, efermi)
    c_full, w_full, n_full = band_moments(energies, rho_d, efermi, emin, emax)
    out["d_band_centre_occ_vs_Ef"] = c_occ              # 28
    out["d_band_centre_full_vs_Ef"] = c_full            # Hammer-Norskov style
    out["d_band_width_occ"] = w_occ                     # 29
    out["d_band_width_full"] = w_full                   # 29 (usually the one to use)

    # ---- 30: filling, in ELECTRONS (primary) and as a fraction (secondary) ----
    n_d_electrons = integrate_to_efermi(energies, rho_d, efermi)          # full lower limit
    out["d_band_filling_electrons"] = n_d_electrons                       # 30, e- / B atom
    out["occupied_d_fraction"] = (float(n_occ_win / n_full)               # 30, 0-1
                                  if (n_full and n_full > 1e-8) else np.nan)
    out["d_states_total_window"] = n_full

    # QC: what fraction of the total d weight falls OUTSIDE the chosen window?
    # 0.00 -> the window captures the whole d manifold; 0.15 -> 15% is being clipped,
    # which biases 29, 30 (fraction) and 34. Continuous, so it can be used as a filter
    # threshold rather than trusting a hard-coded cutoff.
    _, _, n_grid = band_moments(energies, rho_d, efermi, energies[0], energies[-1])
    out["d_weight_missing_fraction"] = (float(max(0.0, 1.0 - n_full / n_grid))
                                        if (n_grid and n_grid > 1e-8) else np.nan)

    # ---- unoccupied d-band centre (empty-state manifold, relevant to adsorbate binding) ----
    c_unocc, w_unocc, n_unocc = band_moments(energies, rho_d, efermi, efermi, emax)
    out["d_band_centre_unocc_vs_Ef"] = c_unocc
    out["d_band_width_unocc"] = w_unocc
    out["d_states_unocc_window"] = n_unocc

    # ---- 31 / 32 / 33: DOS at E_F ------------------------------------------
    out["total_DOS_at_EF"] = dos_near(energies, rho_tot, efermi, ef_window)          # 31
    out["total_DOS_at_EF_per_atom"] = out["total_DOS_at_EF"] / max(n_at, 1)
    out["B_d_DOS_at_EF"] = dos_near(energies, rho_d, efermi, ef_window)              # 32
    out["O_p_DOS_at_EF"] = (dos_near(energies, rho_p, efermi, ef_window)             # 33
                            if n_o else np.nan)
    out["d_fraction_at_EF"] = (out["B_d_DOS_at_EF"] * n_b / out["total_DOS_at_EF"]
                               if out["total_DOS_at_EF"] > 1e-6 else np.nan)

    # ---- spin polarisation at E_F (bonus) ------------------------------------
    if spin_pol:
        tu = dos_near(energies, rho_tot_s[Spin.up], efermi, ef_window)
        td = dos_near(energies, rho_tot_s[Spin.down], efermi, ef_window)
        du = dos_near(energies, rho_d_s[Spin.up], efermi, ef_window)
        dd = dos_near(energies, rho_d_s[Spin.down], efermi, ef_window)
        out["spin_polarisation_at_EF"] = spin_polarisation(tu, td)
        out["spin_polarisation_at_EF_B_d"] = spin_polarisation(du, dd)
    else:
        out["spin_polarisation_at_EF"] = out["spin_polarisation_at_EF_B_d"] = np.nan

    # ---- 34: d-p overlap ------------------------------------------------------
    if n_o:
        cos, integ = spectrum_overlap(energies, rho_d, rho_p, emin, emax)
        cos_o, integ_o = spectrum_overlap(energies, rho_d, rho_p, emin, efermi)
    else:
        cos = integ = cos_o = integ_o = np.nan
    out["d_p_DOS_overlap_cosine"] = cos                      # 34 (primary)
    out["d_p_DOS_overlap_integral"] = integ                  # 34 (unnormalised)
    out["d_p_DOS_overlap_cosine_occ"] = cos_o
    out["d_p_DOS_overlap_integral_occ"] = integ_o

    # ---- O 2p centre/width + charge-transfer energy ---------------------------
    # IMPORTANT: the headline O-2p centre reproduces o2p_scan_all_updated.py /
    # PDOS_USER exactly: full available spectrum, discrete weighted sum, threshold
    # 1e-8, and energies referenced to E_F. Scaling rho_p per O atom does not alter
    # the centroid. We also retain an occupied-only moment as a separate descriptor.
    if n_o:
        # Match the reference script literally: up + abs(down). Pymatgen normally
        # stores both DOS channels as positive values, but abs(down) preserves exact
        # compatibility if a parser/version exposes the down channel with a sign.
        # rho_p_s is per-O-atom (divided by n_O). The reference script thresholds the
        # SUMMED O-p DOS, so multiply back: the centroid is scale-invariant, but the
        # 1e-8 cut is NOT -- a per-atom spectrum is n_O times smaller and would drop a
        # different set of near-threshold points. Restoring the scale makes the mask,
        # and therefore the result, bit-for-bit identical to o2p_scan_all_updated.py.
        rho_p_reference = np.asarray(rho_p_s[Spin.up], dtype=float) * n_o
        if spin_pol:
            rho_p_reference = rho_p_reference + np.abs(
                np.asarray(rho_p_s[Spin.down], dtype=float) * n_o
            )
        o_c_full_plain = reference_band_center(
            energies, rho_p_reference, efermi, threshold=DOS_THRESHOLD
        )
        o_c_occ, o_w_occ, _ = band_moments(energies, rho_p, efermi, emin, efermi)
    else:
        o_c_full_plain = o_c_occ = o_w_occ = np.nan

    # The full-range convention integrates over whatever energy window VASP wrote into
    # the DOS. If EMIN/EMAX are left to VASP's automatic band-spanning default, that
    # window differs BETWEEN materials, and the centroid shifts with it -- so record the
    # grid on every row. If dos_emax_vs_Ef varies materially across the 814, the
    # reference O-2p centres are not strictly comparable material-to-material, and that
    # is a property of the original dataset, not of this script.
    # Stored RELATIVE to E_F for reproducibility (the grid itself is absolute).
    out["dos_emin_vs_Ef"] = float(energies[0] - efermi)
    out["dos_emax_vs_Ef"] = float(energies[-1] - efermi)
    out["dos_npoints"] = int(energies.size)

    out["O_2p_band_centre_vs_Ef"] = o_c_full_plain
    out["O_2p_band_centre_occ_vs_Ef"] = o_c_occ
    out["O_2p_band_width_occ"] = o_w_occ
    out["O_2p_centre_method"] = "PDOS_USER_full_grid_discrete_sum_threshold_1e-8"

    # Delta = eps_d - eps_p. The primary value uses the project's established
    # full-spectrum O-2p target; an occupied/occupied version is also supplied.
    # PRIMARY physical d-p alignment descriptor: both centres from the OCCUPIED manifold,
    # i.e. one consistent integration convention on both sides.
    # `charge_transfer_energy` below mixes conventions (occupied d vs full-spectrum O 2p)
    # and exists for compatibility with the established O-2p target.
    out["charge_transfer_energy"] = (c_occ - o_c_full_plain
                                     if np.isfinite(c_occ) and np.isfinite(o_c_full_plain)
                                     else np.nan)
    out["charge_transfer_energy_occ"] = (c_occ - o_c_occ
                                         if np.isfinite(c_occ) and np.isfinite(o_c_occ)
                                         else np.nan)
    out["charge_transfer_energy_full"] = (c_full - o_c_full_plain
                                          if np.isfinite(c_full) and np.isfinite(o_c_full_plain)
                                          else np.nan)

    # ---- 35 / 36: global-frame eg and t2g occupancies --------------------------
    acc = {k: [] for k in ("eg_up", "eg_dn", "t2g_up", "t2g_dn")}
    mag_pdos = []
    pdos_complete = True
    for i in b_idx:
        pdos = cdos.pdos[structure[i]]
        # cache the arrays once per site instead of re-indexing the dict per orbital
        cache = {(orb, s): pdos[orb][s]
                 for orb in T2G + EG if orb in pdos
                 for s in spins if s in pdos[orb]}
        if len(cache) != len(T2G + EG) * len(spins):
            pdos_complete = False           # LORBIT != 11, or a missing lm channel

        def _sum(orbs, spin):
            tot = 0.0
            for orb in orbs:
                arr = cache.get((orb, spin))
                if arr is None:
                    return np.nan
                tot += integrate_to_efermi(energies, arr, efermi)
            return tot

        eg_u, t_u = _sum(EG, Spin.up), _sum(T2G, Spin.up)
        if spin_pol:
            eg_d, t_d = _sum(EG, Spin.down), _sum(T2G, Spin.down)
            mag_pdos.append((eg_u + t_u) - (eg_d + t_d))
        else:
            eg_d = t_d = np.nan     # ISPIN=1: the single channel is already spin-summed
            mag_pdos.append(0.0)
        acc["eg_up"].append(eg_u); acc["eg_dn"].append(eg_d)
        acc["t2g_up"].append(t_u); acc["t2g_dn"].append(t_d)

    def _mean(k):
        a = np.asarray(acc[k], dtype=float)
        return float(np.nanmean(a)) if a.size and not np.all(np.isnan(a)) else np.nan

    eg_u, eg_d, t_u, t_d = _mean("eg_up"), _mean("eg_dn"), _mean("t2g_up"), _mean("t2g_dn")
    eg_tot = eg_u + eg_d if spin_pol else eg_u
    t2g_tot = t_u + t_d if spin_pol else t_u

    out.update({
        "global_eg_occupancy": eg_tot,                  # 35 (global Cartesian frame)
        "global_t2g_occupancy": t2g_tot,                # 36 (global Cartesian frame)
        "global_eg_occ_up": eg_u, "global_eg_occ_down": eg_d,
        "global_t2g_occ_up": t_u, "global_t2g_occ_down": t_d,
        "d_occupancy_total": eg_tot + t2g_tot,          # frame-invariant
        "eg_t2g_ratio": (eg_tot / t2g_tot) if t2g_tot and t2g_tot > 1e-6 else np.nan,
        # Per-site PDOS moments. The signed mean is descriptor 37's definition; the
        # abs mean is the AFM-safe partner and is what the OUTCAR fallback needs,
        # since abs(mean) of a compensated AFM is zero while mean(abs) is not.
        "B_mag_from_pdos": _nan_safe(np.nanmean, mag_pdos),
        "B_mag_abs_from_pdos": _nan_safe(np.nanmean, np.abs(np.asarray(mag_pdos,
                                                                       dtype=float))),
        "B_mag_max_from_pdos": _nan_safe(np.nanmax, np.abs(np.asarray(mag_pdos,
                                                                      dtype=float))),
        "B_mag_spread_from_pdos": (_nan_safe(np.nanmax, mag_pdos)
                                   - _nan_safe(np.nanmin, mag_pdos)),
        "spectra_source": "vasprun_pdos",
        "descriptor_source": "VASPRUN_DOS",      # full 28-36 set available
        # ---- explicit QC flags: filter on these, do not infer from NaN ----
        "pdos_complete": int(pdos_complete),        # all 5 lm-resolved d orbitals, all B sites
        "projection_complete": int(bool(n_o) and o_p_complete),   # O p present on every O site
    })
    return out


def descriptors_from_vasprun(vr: Vasprun, b_idx, o_idx, d_window, ef_window,
                             metal_tol: float = 0.02) -> dict:
    cdos = vr.complete_dos
    spin_pol = bool(vr.parameters.get("ISPIN", 1) == 2)
    out = descriptors_from_cdos(cdos, spin_pol, b_idx, o_idx, d_window, ef_window)
    out.update(band_gap_from_vasprun(vr, cdos, spin_pol, metal_tol))
    return out


# ==========================================================================
# PROCAR fallback (35/36 only -- PROCAR carries no DOS)
# ==========================================================================
def occupancies_from_procar(procar_path: Path, b_idx: list[int]) -> dict:
    from pymatgen.io.vasp.outputs import Procar

    pc = Procar(str(procar_path))
    if getattr(pc, "occupancies", None) is None:
        raise RuntimeError("Procar lacks occupancies; pymatgen too old for this fallback")

    weights = np.asarray(pc.weights, dtype=float)
    oi = {n: i for i, n in enumerate(pc.orbitals)}
    t2g_i = [oi[o] for o in ("dxy", "dyz", "dxz")]
    eg_i = [oi[o] for o in ("dz2", "dx2")]

    res: dict = {"eg": {}, "t2g": {}}
    for spin, proj in pc.data.items():                        # (nk, nb, nion, norb)
        occ = np.asarray(pc.occupancies[spin], dtype=float)   # (nk, nb)
        w = weights[:, None] * occ
        for key, cols in (("eg", eg_i), ("t2g", t2g_i)):
            contrib = proj[:, :, :, cols].sum(axis=3)
            res[key][spin] = float(np.einsum("kb,kbi->i", w, contrib)[b_idx].mean())

    spin_pol = Spin.down in res["eg"]
    eg_u, t_u = res["eg"][Spin.up], res["t2g"][Spin.up]
    eg_d, t_d = res["eg"].get(Spin.down, np.nan), res["t2g"].get(Spin.down, np.nan)
    eg_tot = eg_u + eg_d if spin_pol else eg_u
    t2g_tot = t_u + t_d if spin_pol else t_u

    return {
        "global_eg_occupancy": eg_tot, "global_t2g_occupancy": t2g_tot,
        "global_eg_occ_up": eg_u, "global_eg_occ_down": eg_d,
        "global_t2g_occ_up": t_u, "global_t2g_occ_down": t_d,
        "d_occupancy_total": eg_tot + t2g_tot,
        "eg_t2g_ratio": (eg_tot / t2g_tot) if t2g_tot and t2g_tot > 1e-6 else np.nan,
        # PROCAR gives site-averaged occupancies only, so the signed and absolute
        # moments coincide here; there are no per-site values left to differ.
        "B_mag_from_pdos": (eg_u + t_u) - (eg_d + t_d) if spin_pol else 0.0,
        "B_mag_abs_from_pdos": abs((eg_u + t_u) - (eg_d + t_d)) if spin_pol else 0.0,
        "B_mag_max_from_pdos": abs((eg_u + t_u) - (eg_d + t_d)) if spin_pol else 0.0,
        "B_mag_spread_from_pdos": np.nan,
        "is_spin_polarised": int(spin_pol),
        "spectra_source": "procar_no_dos",
        "descriptor_source": "PROCAR_FALLBACK",  # 28-34 NOT available on this row
        "pdos_complete": 0, "projection_complete": 0, "bandgap_available": 0,
    }


# ==========================================================================
# Descriptor 37: magnetic moments from OUTCAR
# ==========================================================================
MAG_KEYS = ("B_magnetic_moment", "B_mag_abs_mean", "B_mag_d_only",
            "B_mag_max", "B_mag_spread")


def _nan_safe(fn, arr) -> float:
    """np.nanmean/nanmax on an all-NaN slice warns and returns NaN; do it quietly."""
    a = np.asarray(arr, dtype=float)
    if a.size == 0 or np.all(np.isnan(a)):
        return np.nan
    return float(fn(a))


def read_total_magnetization(oc: Outcar, spin_pol: bool | None) -> tuple[float, int]:
    """
    Cell total magnetisation, returned as (value, available_flag).

    THE v3 BUG LIVED HERE.  v3 wrote

        total = float(getattr(oc, "total_mag", np.nan) or np.nan)

    Python treats 0.0 as falsy, so `0.0 or np.nan` evaluates to np.nan: any cell
    whose net moment was exactly zero got recorded as missing data. That is not a
    rare edge case in this dataset -- Ni4+ (t2g6), square-planar Cu3+ (d8),
    low-spin Co3+ (d6) and fully compensated antiferromagnets all sit at exactly
    zero, and 17 of the 198 sampled DOS runs were being voided by it.

    `getattr(..., np.nan)` was also the wrong guard: the attribute always exists
    on an Outcar, it is its VALUE that is None when VASP reported no magnetisation
    (an ISPIN=1 run). So test for None explicitly, and treat a non-spin-polarised
    run as an exact zero rather than as unknown.
    """
    raw = getattr(oc, "total_mag", None)
    if raw is not None:
        return float(raw), 1          # includes a legitimate 0.0
    if spin_pol is False:
        return 0.0, 1                 # ISPIN=1: zero by construction, not unknown
    return np.nan, 0                  # genuinely not reported


def moments_from_outcar(outcar_path: Path, b_idx: list[int],
                        spin_pol: bool | None = None) -> dict:
    """
    Descriptor 37 from the OUTCAR per-ion magnetisation table.

    `spin_pol` comes from ISPIN in the vasprun and is optional only so the
    function stays callable in isolation from the unit tests; pass it whenever
    it is known, or ISPIN=1 runs fall back to NaN instead of an exact zero.
    """
    oc = Outcar(str(outcar_path))
    mags = oc.magnetization
    total, total_ok = read_total_magnetization(oc, spin_pol)

    if not mags:
        return {**{k: np.nan for k in MAG_KEYS},
                "total_magnetization": total,
                "total_magnetization_available": total_ok,
                "mag_source": "none", "magnetization_available": 0}

    # A truncated or mismatched OUTCAR indexes fewer ions than the structure has.
    # Left alone this surfaces as a bare IndexError three frames up, which the
    # caller records as an unhelpful one-line error string.
    if b_idx and max(b_idx) >= len(mags):
        raise RuntimeError(
            f"OUTCAR magnetisation table lists {len(mags)} ion(s) but the structure "
            f"indexes B sites up to {max(b_idx)}; OUTCAR and vasprun.xml disagree "
            f"(different run, or a truncated OUTCAR)")

    tot = np.array([float(mags[i].get("tot", np.nan)) for i in b_idx])
    dmg = np.array([float(mags[i].get("d", np.nan)) for i in b_idx])
    return {
        "B_magnetic_moment": _nan_safe(np.nanmean, tot),          # 37 as defined (signed)
        "B_mag_abs_mean": _nan_safe(np.nanmean, np.abs(tot)),     # AFM-safe -> ML feature
        "B_mag_d_only": _nan_safe(np.nanmean, dmg),
        "B_mag_max": _nan_safe(np.nanmax, np.abs(tot)),
        # >0 => inequivalent B sites. Signed on purpose: an AFM pair at +3/-3
        # must read 6, not 0.
        "B_mag_spread": _nan_safe(np.nanmax, tot) - _nan_safe(np.nanmin, tot),
        "total_magnetization": total,
        "total_magnetization_available": total_ok,
        "mag_source": "outcar",
        "magnetization_available": 1,
    }


def moments_from_pdos(row: dict, spin_pol: bool | None) -> dict:
    """
    OUTCAR missing or unreadable -> fall back to the PDOS-integrated moments.

    Returns the SAME key set as `moments_from_outcar`, so a fallback row keeps the
    full magnetism column block instead of quietly losing B_mag_abs_mean, B_mag_max
    and B_mag_spread (v3 filled only B_magnetic_moment, and the rest arrived as NaN
    for a reason that had nothing to do with the physics).

    `B_mag_abs_mean` is taken from `B_mag_abs_from_pdos`, the mean of |m_i| over B
    sites -- NOT abs() of the signed mean, which would collapse to zero for an
    antiferromagnet and defeat the point of the column.
    """
    return {
        "B_magnetic_moment": row.get("B_mag_from_pdos", np.nan),
        "B_mag_abs_mean": row.get("B_mag_abs_from_pdos", np.nan),
        "B_mag_d_only": np.nan,       # PAW s/p/d split is OUTCAR-only
        "B_mag_max": row.get("B_mag_max_from_pdos", np.nan),
        "B_mag_spread": row.get("B_mag_spread_from_pdos", np.nan),
        # The cell total covers every ion, not just the B sites, so it cannot be
        # reconstructed from a B-site PDOS. Zero is still exact for ISPIN=1.
        "total_magnetization": 0.0 if spin_pol is False else np.nan,
        "total_magnetization_available": int(spin_pol is False),
        "mag_source": "pdos_fallback",
        "magnetization_available": 0,
    }


# ==========================================================================
# Identifier extraction
# ==========================================================================
DEFAULT_ID_REGEX = r"^(mp-\d+)"


def parse_material_id(folder_name: str, id_regex: str = DEFAULT_ID_REGEX) -> tuple[str, int]:
    """
    Calculation folders are often named `mp-1002570_KMnO2` while the master CSV keys on
    `mp-1002570`. Merging on the raw folder name then fails SILENTLY -- every descriptor
    column comes back NaN and nothing warns you. Extract the MP id.

    Returns (material_id, matched) where matched=0 means the regex did not fire and the
    full folder name is being used as the key (flagged as `id_regex_matched` in the CSV
    and counted in the merge report).
    """
    m = re.match(id_regex, folder_name)
    return (m.group(1), 1) if m else (folder_name, 0)


# ==========================================================================
# Per-directory driver
# ==========================================================================
def parse_b_site_label(value) -> tuple[str, ...]:
    """Parse an authoritative B_site label from the master table into element
    symbols. Handles the separators the upstream scripts actually emit:
    'Fe', 'Fe;Co', 'Fe/Co', 'Fe,Co', 'Fe Co', and tolerates surrounding
    whitespace/brackets. Returns () when the label is blank/unusable."""
    if value is None:
        return ()
    if isinstance(value, float) and np.isnan(value):
        return ()
    text = str(value).strip().strip("[](){}").replace("'", "").replace('"', "")
    if not text or text.lower() in {"nan", "none", "na", ""}:
        return ()
    parts = re.split(r"[;/,\s|+]+", text)
    symbols = []
    for part in parts:
        # strip oxidation states / digits, e.g. 'Fe3+' -> 'Fe'
        symbol = re.sub(r"[^A-Za-z]", "", part).strip()
        if not symbol:
            continue
        symbol = symbol[0].upper() + symbol[1:].lower()
        if symbol not in symbols:
            symbols.append(symbol)
    return tuple(symbols)


def file_signature(path: Path) -> str:
    """Cheap, stable fingerprint of one source file: size and mtime. Used to
    detect that a DFT calculation was rerun/corrected in place, which
    status+settings+version alone cannot see."""
    try:
        if not path.exists():
            return "missing"
        file_stat = path.stat()
        return f"{file_stat.st_size}:{file_stat.st_mtime_ns}"
    except OSError as exc:                                        # noqa: BLE001
        return f"unreadable:{exc.errno}"


def dos_source_signatures(dos_dir: Optional[Path]) -> dict:
    """Signatures for every source file this script reads from a dos/ folder.
    A change in any of them must force a reparse."""
    if dos_dir is None:
        return {"vasprun_signature": "missing", "outcar_signature": "missing",
                "procar_signature": "missing"}
    return {
        "vasprun_signature": file_signature(dos_dir / "vasprun.xml"),
        "outcar_signature": file_signature(dos_dir / "OUTCAR"),
        "procar_signature": file_signature(dos_dir / "PROCAR"),
    }


def load_structure_for_fallback(dos_dir: Path):
    """Load a structure WITHOUT vasprun.xml, so the PROCAR fallback can still
    identify B-site indices when vasprun.xml is missing or dies before the
    structure is established. Previously b_idx was only ever set inside the
    vasprun branch, so `desc is None and procar.is_file() and b_idx` could
    never fire in exactly the case the fallback exists for."""
    candidates = [dos_dir / "POSCAR", dos_dir / "CONTCAR",
                  dos_dir.parent / "optimization" / "CONTCAR",
                  dos_dir.parent / "optimization" / "POSCAR"]
    for path in candidates:
        try:
            if path.is_file() and path.stat().st_size > 0:
                return Structure.from_file(str(path)), str(path)
        except Exception:                                          # noqa: BLE001
            continue
    raise RuntimeError("PROCAR exists but no readable structure file "
                       "(dos/POSCAR, dos/CONTCAR, optimization/CONTCAR) "
                       "is available to identify B-site indices")


def select_b_indices(structure, hint_symbols, b_elements) -> tuple:
    """Choose B-site indices, preferring the authoritative master B_site.

    Returns (b_idx, info_dict). The info dict records which source was used,
    whether every hinted element was actually found, and which were missing -
    a hint of 'Fe;Co' matching only Fe must not be reported as a clean
    authoritative match, since that usually means a wrong master label or the
    wrong structure.
    """
    info = {"b_site_source": "", "b_elements_fallback": 0,
            "b_site_fallback_reason": "",
            "b_site_hint_used": ";".join(sorted(hint_symbols)) if hint_symbols else "",
            "B_site_hint_status": "NO_HINT", "B_site_hint_missing": ""}

    present = {site.specie.symbol for site in structure}
    if hint_symbols:
        missing = sorted(set(hint_symbols) - present)
        matched = [i for i, s in enumerate(structure)
                   if s.specie.symbol in hint_symbols]
        if matched and not missing:
            info.update({"b_site_source": "master", "B_site_hint_status": "FULL_MATCH"})
            return matched, info
        if matched and missing:
            # Some hinted elements are absent: use what matched but say so.
            info.update({"b_site_source": "master",
                         "B_site_hint_status": "PARTIAL_MATCH",
                         "B_site_hint_missing": ";".join(missing),
                         "b_elements_fallback": 1,
                         "b_site_fallback_reason": "MASTER_HINT_PARTIAL"})
            return matched, info
        info["B_site_hint_status"] = "NO_MATCH"
        info["B_site_hint_missing"] = ";".join(missing)

    matched = [i for i, s in enumerate(structure) if s.specie.symbol in b_elements]
    if matched:
        # Reaching this branch at all means the authoritative label was not
        # used - either it was absent or it did not match the cell. Both are
        # fallbacks, so b_elements_fallback must be 1 in both cases; flagging
        # only the second made "no master hint at all" look authoritative.
        info.update({"b_site_source": "b_elements_config",
                     "b_elements_fallback": 1,
                     "b_site_fallback_reason": ("MASTER_HINT_NO_MATCH"
                                                if hint_symbols
                                                else "NO_MASTER_HINT")})
        return matched, info

    matched = [i for i, s in enumerate(structure) if s.specie.is_transition_metal]
    if matched:
        info.update({"b_site_source": "transition_metal_scan",
                     "b_elements_fallback": 1,
                     "b_site_fallback_reason": "NOT_IN_B_ELEMENTS_CONFIG"})
        return matched, info

    return [], info


def classify_completeness(row: dict) -> dict:
    """Decide dos_completeness / dos_quality_status / status for a parsed row.

    Levels (dos_completeness):
      FULL                      - VASPRUN, converged, PDOS + O-p projection
                                  complete, band gap available
      DOS_COMPLETE_GAP_MISSING  - everything but a usable band gap
      PROJECTION_INCOMPLETE     - O-p projection unavailable (O-2p block bad)
      PDOS_INCOMPLETE           - no site/orbital PDOS (LORBIT?)
      UNCONVERGED               - SCF did not converge
      PROCAR_PARTIAL            - occupancies only, from the PROCAR fallback
    Only FULL is status="ok"; every other level is status="partial".
    """
    def flag(name):
        value = row.get(name)
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return None
        try:
            return int(float(value))
        except (TypeError, ValueError):
            return None

    # The authoritative B sublattice outranks every other quality signal: if the
    # master's B_site was not fully found in the cell, the B-projected
    # descriptors describe a different sublattice than the row claims, and no
    # amount of clean DOS makes that FULL.
    hint_status = str(row.get("B_site_hint_status", "")).strip()
    if hint_status in {"PARTIAL_MATCH", "NO_MATCH"}:
        missing = str(row.get("B_site_hint_missing", "")).strip()
        return {"dos_completeness": "B_SITE_MISMATCH",
                "dos_quality_status": "B_SITE_MISMATCH", "status": "partial",
                "error": (str(row.get("error", ""))
                          + f" | authoritative B_site mismatch: {hint_status}"
                          + (f"; missing {missing}" if missing else ""))}

    source = str(row.get("descriptor_source", "")).strip()
    if source == "PROCAR_FALLBACK":
        return {"dos_completeness": "PROCAR_PARTIAL",
                "dos_quality_status": "PROCAR_PARTIAL", "status": "partial",
                "error": row.get("error", "")}
    if source != FULL_DESCRIPTOR_SOURCE:
        # No confirmed extraction source - the QC flags below describe a
        # provenance we cannot vouch for, so the row must not be promoted to
        # FULL on their word alone. Matters most during legacy migration,
        # where old or damaged rows can carry flags without a source.
        return {"dos_completeness": "UNKNOWN_SOURCE",
                "dos_quality_status": "UNKNOWN_SOURCE", "status": "partial",
                "error": (str(row.get("error", ""))
                          + f" | unsupported or missing descriptor source: "
                            f"{source or '(blank)'}")}

    converged = flag("converged_electronic")
    pdos = flag("pdos_complete")
    projection = flag("projection_complete")
    bandgap = flag("bandgap_available")

    note = ""
    if converged == 0:
        level, quality = "UNCONVERGED", "UNCONVERGED"
        note = " | electronically unconverged (SCF did not reach EDIFF)"
    elif pdos == 0:
        level, quality = "PDOS_INCOMPLETE", "PDOS_INCOMPLETE"
        note = " | site/orbital PDOS unavailable (LORBIT?)"
    elif projection == 0:
        level, quality = "PROJECTION_INCOMPLETE", "PROJECTION_INCOMPLETE"
        note = " | O-p projection unavailable (O-2p descriptors unreliable)"
    elif bandgap == 0:
        level, quality = "DOS_COMPLETE_GAP_MISSING", "GAP_MISSING"
        note = " | band gap unavailable"
    elif None in (converged, pdos, projection, bandgap):
        level, quality = "UNKNOWN", "UNKNOWN"
        note = " | completeness flags missing"
    else:
        level, quality = "FULL", "CONVERGED"

    return {"dos_completeness": level, "dos_quality_status": quality,
            "status": "ok" if level == "FULL" else "partial",
            "error": row.get("error", "") + note}


def process_directory(dos_dir: Path, b_elements, axis_tol: float,
                      d_window, ef_window: float, metal_tol: float = 0.02,
                      id_regex: str = DEFAULT_ID_REGEX,
                      b_site_hint=None) -> dict:
    """Parse one dos/ folder into a descriptor row.

    `b_site_hint` is the authoritative B_site label for this material_id,
    taken from the paired master table. When it resolves to element symbols
    that are actually present in the structure, ONLY those elements are
    treated as B sites - selecting every Fe/Mn/Co/Ni/Cu atom in the cell
    (the pre-v5 behaviour) wrongly swept in any such element sitting outside
    the intended B sublattice (e.g. on the A site or in a secondary phase),
    which corrupts every B-projected descriptor. The broad transition-metal
    scan is kept only as a fallback and is flagged via b_elements_fallback.
    """
    folder = dos_dir.parent.name
    mid, matched = parse_material_id(folder, id_regex)
    row = {"material_id": mid, "calculation_folder": folder, "id_regex_matched": matched,
           "dos_dir": str(dos_dir), "status": "ok", "error": ""}
    row.update(dos_source_signatures(dos_dir))
    vasprun, outcar, procar = (dos_dir / "vasprun.xml", dos_dir / "OUTCAR", dos_dir / "PROCAR")
    structure, desc, b_idx = None, None, []
    hint_symbols = parse_b_site_label(b_site_hint)
    # Recorded even when parsing fails, so a later change of the master's
    # B_site can be detected as a reason to reparse this row.
    row["b_site_hint_used"] = ";".join(sorted(hint_symbols)) if hint_symbols else ""

    if vasprun.is_file():
        try:
            vr = Vasprun(str(vasprun), parse_potcar_file=False, parse_projected_eigen=False)
            structure = vr.final_structure
            o_idx = [i for i, s in enumerate(structure) if s.specie.symbol == "O"]

            b_idx, b_info = select_b_indices(structure, hint_symbols, b_elements)
            row.update(b_info)
            if not b_idx:
                raise RuntimeError(
                    f"no B-site element from {b_elements}, and no transition metal "
                    f"at all in {structure.composition.reduced_formula}")
            if b_info["B_site_hint_status"] == "PARTIAL_MATCH":
                row["error"] += (f" | master B_site {b_info['b_site_hint_used']} only "
                                 f"partially present (missing "
                                 f"{b_info['B_site_hint_missing']})")
            elif b_info["B_site_hint_status"] == "NO_MATCH":
                row["error"] += (f" | master B_site {b_info['b_site_hint_used']} absent "
                                 f"from cell; fell back to {b_info['b_site_source']}")
            elif b_info["b_site_source"] == "transition_metal_scan":
                row["error"] += (f" | B-site not in {b_elements}; fell back to TM(s) "
                                 f"{sorted({structure[i].specie.symbol for i in b_idx})}")

            row["B_elements_used"] = ",".join(
                sorted({structure[i].specie.symbol for i in b_idx}))
            row.update({"n_B_sites": len(b_idx), "n_O_sites": len(o_idx),
                        "n_atoms": len(structure),
                        "converged_electronic": int(vr.converged_electronic),
                        "nelect": float(vr.parameters.get("NELECT", np.nan))})
            desc = descriptors_from_vasprun(vr, b_idx, o_idx, d_window,
                                            ef_window, metal_tol)
        except Exception as exc:                                  # noqa: BLE001
            row["error"] = f"vasprun: {exc}"

    if desc is None and procar.is_file():
        try:
            if not b_idx:
                # vasprun.xml was missing or died before the structure existed,
                # so get the geometry from POSCAR/CONTCAR instead - otherwise
                # the fallback could never fire in the case it exists for.
                structure, structure_path = load_structure_for_fallback(dos_dir)
                b_idx, b_info = select_b_indices(structure, hint_symbols, b_elements)
                row.update(b_info)
                if not b_idx:
                    raise RuntimeError("no B-site indices from the fallback structure")
                row["B_elements_used"] = ",".join(
                    sorted({structure[i].specie.symbol for i in b_idx}))
                row.update({"n_B_sites": len(b_idx),
                            "n_O_sites": sum(1 for s in structure
                                             if s.specie.symbol == "O"),
                            "n_atoms": len(structure)})
                row["error"] += f" | structure from {Path(structure_path).name}"
            desc = occupancies_from_procar(procar, b_idx)
            row["error"] += " | PROCAR fallback (28-34 unavailable)"
        except Exception as exc:                                  # noqa: BLE001
            row["error"] += f" | procar: {exc}"

    if desc is None:
        row["status"] = "failed"
        row["error"] = row["error"] or "no usable vasprun.xml or PROCAR"
        return row
    row.update(desc)

    # A PROCAR fallback yields only orbital occupancies - the DOS-derived
    # block (band gap, d-band moments, O-2p, overlaps, charge transfer) is
    # simply absent. Calling that "ok" would let row_is_up_to_date() skip
    # the row forever, so a later repaired vasprun.xml would never be picked
    # up. Mark it partial: it stays eligible for retry and upgrades itself
    # automatically once a readable vasprun.xml appears.
    if str(row.get("descriptor_source", "")) == "PROCAR_FALLBACK":
        row["status"] = "partial"

    # Explicit completeness model. "readable vasprun.xml" is NOT the same as
    # "full descriptor set": a run can parse cleanly yet have LORBIT off
    # (pdos_complete=0), no O-p projection (projection_complete=0), no band
    # gap, or an unconverged SCF. Calling all of those "ok" let
    # row_is_up_to_date() skip them forever, so they could never be repaired.
    # Anything short of FULL is status="partial" and stays eligible for retry.
    row.update(classify_completeness(row))

    # ISPIN, needed so an unreported cell total on a non-spin-polarised run is
    # recorded as an exact 0.0 rather than as missing.
    _isp = row.get("is_spin_polarised")
    spin_pol = bool(_isp) if _isp is not None else None

    if outcar.is_file():
        try:
            row.update(moments_from_outcar(outcar, b_idx, spin_pol))
        except Exception as exc:                                  # noqa: BLE001
            row["error"] += f" | outcar: {exc}"
            row.update(moments_from_pdos(row, spin_pol))
    else:
        row["error"] += " | no OUTCAR (magnetism from PDOS)"
        row.update(moments_from_pdos(row, spin_pol))

    if structure is not None:
        try:
            dev, nb = bond_axis_deviation(structure, b_idx)
            # An incomplete BO6 (4-5 oxygens inside the accepted shell) must not
            # pass the orbital-frame check just because the bonds it DOES have
            # happen to be axis-aligned - the t2g/eg decomposition needs the full
            # octahedron, not a well-behaved fragment of one.
            expected_bonds = 6 * len(b_idx)
            row.update({"octa_max_axis_dev_deg": dev, "octa_n_bonds": nb,
                        "octa_n_bonds_expected": expected_bonds,
                        "octa_frame_complete": int(nb == expected_bonds),
                        "octa_frame_ok": int(nb == expected_bonds and dev <= axis_tol)})
        except Exception as exc:                                  # noqa: BLE001
            row["error"] += f" | octa: {exc}"

    return row

# ==========================================================================
# Incremental-update helpers
# ==========================================================================
def ensure_object_column(dataframe: pd.DataFrame, column: str) -> None:
    """Ensure a column exists and is object dtype, so a later single-cell
    `.at[]` assignment can hold any mix of strings/numbers/NaN.

    Two failure modes this guards against:
    - `dataframe[column] = np.nan` on a MISSING column creates float64;
      writing a string into it then raises.
    - An EXISTING column can be float64 for the wrong reason: an all-empty-
      string column (e.g. `error` on a fully successful run) round-trips
      through CSV as all-NaN and is re-inferred as float64 on the next run.
    """
    if column not in dataframe.columns:
        dataframe[column] = pd.Series(
            [np.nan] * len(dataframe), index=dataframe.index, dtype=object
        )
    elif dataframe[column].dtype != object:
        dataframe[column] = dataframe[column].astype(object)


def value_is_blank(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and np.isnan(value):
        return True
    if isinstance(value, str) and value.strip() == "":
        return True
    return False


def values_equal(stored: object, current: object) -> bool:
    """NaN/blank-aware, tolerant equality between a value already stored in a
    CSV cell and the corresponding current value."""
    stored_blank = value_is_blank(stored)
    current_blank = value_is_blank(current)
    if stored_blank or current_blank:
        return stored_blank and current_blank
    if isinstance(current, (int, float)) and not isinstance(current, bool):
        try:
            return abs(float(stored) - float(current)) <= 1e-9
        except (TypeError, ValueError):
            return False
    return str(stored).strip() == str(current).strip()


def validate_material_id_column(dataframe: pd.DataFrame, table_label: str) -> None:
    """material_id must be present, nonblank and unique in every input and
    output table. Exits with a clear error otherwise."""
    if "material_id" not in dataframe.columns:
        sys.exit(f"ERROR: {table_label} is missing a 'material_id' column")

    raw = dataframe["material_id"]
    blank_mask = raw.isna() | (raw.astype(str).str.strip() == "")
    if blank_mask.any():
        sys.exit(f"ERROR: {table_label} has {int(blank_mask.sum())} row(s) with "
                 f"a blank or missing material_id")

    stripped = raw.astype(str).str.strip()
    duplicated_mask = stripped.duplicated(keep=False)
    if duplicated_mask.any():
        counts = stripped[duplicated_mask].value_counts()
        details = ", ".join(f"{mid} (x{count})" for mid, count in counts.items())
        sys.exit(f"ERROR: {table_label} contains duplicate material_id values: {details}")


def load_existing_table(path: Path, table_label: str) -> Optional[pd.DataFrame]:
    if not path.exists():
        return None
    dataframe = pd.read_csv(path, dtype={"material_id": str})
    validate_material_id_column(dataframe, table_label)
    return dataframe


def backup_existing_file(path: Path) -> Optional[Path]:
    """Timestamped backup taken before an existing file is modified."""
    if not path.exists():
        return None
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    backup_path = path.with_name(f"{path.name}.bak.{timestamp}")
    shutil.copy2(path, backup_path)
    return backup_path


def atomic_write_csv(dataframe: pd.DataFrame, path: Path) -> None:
    """Write a CSV atomically (temp file + os.replace) so an interrupted run
    cannot leave a truncated output. Preserves existing permission bits."""
    previous_mode = path.stat().st_mode if path.exists() else None
    descriptor, tmp_name = tempfile.mkstemp(
        dir=str(path.parent) or ".", prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(descriptor, "w", newline="") as handle:
            dataframe.to_csv(handle, index=False)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    if previous_mode is not None:
        os.chmod(path, stat.S_IMODE(previous_mode))


def tables_equal(left: pd.DataFrame, right: pd.DataFrame) -> bool:
    """Content-based equality ignoring row order and dtype/formatting. A
    set-of-material_id comparison would miss a row whose VALUES changed."""
    if set(left.columns) != set(right.columns) or len(left) != len(right):
        return False
    columns = list(left.columns)
    lf, rt = left[columns].copy(), right[columns].copy()
    lf["material_id"] = lf["material_id"].astype(str).str.strip()
    rt["material_id"] = rt["material_id"].astype(str).str.strip()
    lf = lf.sort_values("material_id").reset_index(drop=True)
    rt = rt.sort_values("material_id").reset_index(drop=True)
    if not (lf["material_id"] == rt["material_id"]).all():
        return False
    for column in columns:
        for a, b in zip(lf[column], rt[column]):
            if not values_equal(a, b):
                return False
    return True


LEGACY_MIGRATION_COLUMNS = {
    "b_site_hint_used", "master_b_site_hint_current",
    "descriptor_current_for_master", "descriptor_stale_reason",
    "legacy_b_site_provenance_inferred", "state_schema_version",
    "b_site_hint_authoritative", "legacy_descriptor_compatibility",
    "legacy_descriptor_compatibility_basis", "dos_completeness",
    "dos_quality_status", "status",
}


def restore_original_formatting(
    working: pd.DataFrame,
    raw_snapshot: Optional[pd.DataFrame],
    unchanged_ids: set,
    script3_owned: set,
    skip_columns: set,
    migrated_ids: Optional[set] = None,
) -> pd.DataFrame:
    """Put back the EXACT original text of an existing CSV wherever this run
    did not itself produce a new value, so a rerun cannot silently reformat
    data it never touched (e.g. an int column becoming 1.0 once a NaN is
    introduced elsewhere by an unrelated row).

    Three column classes, handled differently:
      - `skip_columns`  : never restored. These were deliberately refreshed
                          from the current master this run; restoring the old
                          text would undo the synchronisation.
      - `script3_owned` : restored only for material_ids in `unchanged_ids`,
                          i.e. rows this run did not touch.
      - everything else : manual/unknown/audit columns - restored for every
                          material_id the snapshot has, always.

    `migrated_ids` are rows whose legacy provenance was just reconstructed.
    They are otherwise unchanged, so their descriptor text IS restored
    byte-for-byte (band_gap stays "1.000000", not "1.0"); only the specific
    cells migration deliberately wrote are held back. Excluding them from
    restoration wholesale would keep the migration but silently reformat
    every other historical value on the row.
    """
    if raw_snapshot is None:
        return working

    result = working.copy()
    result["material_id"] = result["material_id"].astype(str).str.strip()
    raw = raw_snapshot.copy()
    raw["material_id"] = raw["material_id"].astype(str).str.strip()
    raw_indexed = raw.set_index("material_id")
    raw_ids = set(raw_indexed.index)

    for column in raw_indexed.columns:
        if column == "material_id" or column in skip_columns:
            continue
        ensure_object_column(result, column)
        target_ids = unchanged_ids if column in script3_owned else raw_ids
        if migrated_ids and column in LEGACY_MIGRATION_COLUMNS:
            target_ids = target_ids - migrated_ids
        if not target_ids:
            continue
        mask = result["material_id"].isin(target_ids) & result["material_id"].isin(raw_ids)
        if not mask.any():
            continue
        column_as_object = result[column].astype(object)
        column_as_object.loc[mask] = result.loc[mask, "material_id"].map(raw_indexed[column])
        result[column] = column_as_object

    return result


def row_is_fully_complete(row: pd.Series) -> bool:
    """Fully complete == the whole VASPRUN DOS descriptor set was extracted.

    status=="ok" plus descriptor_source=="VASPRUN_DOS" is NOT sufficient on
    its own: a row written by an older version, or hand-edited, can carry
    those two while pdos_complete / projection_complete / bandgap_available /
    converged_electronic are 0. Such a row would then be skipped forever and
    could never be repaired, so the QC flags are re-checked here as well as
    at extraction time."""
    if str(row.get("status", "")) != "ok":
        return False
    if str(row.get("descriptor_source", "")) != FULL_DESCRIPTOR_SOURCE:
        return False
    completeness = str(row.get("dos_completeness", "")).strip()
    if completeness and completeness != "FULL":
        return False
    # A row whose stored B_site hint only partially matched the structure is
    # not a valid full result, whatever its DOS flags say.
    hint_status = str(row.get("B_site_hint_status", "")).strip()
    if hint_status and hint_status not in {"NO_HINT", "FULL_MATCH"}:
        return False
    # A row already marked not-current-for-the-master must never be skipped.
    current_for_master = row.get("descriptor_current_for_master", None)
    if current_for_master is not None and not (
            isinstance(current_for_master, float) and np.isnan(current_for_master)):
        try:
            if int(float(current_for_master)) != 1:
                return False
        except (TypeError, ValueError):
            return False
    for column in ("pdos_complete", "projection_complete", "bandgap_available",
                   "converged_electronic"):
        value = row.get(column, None)
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return False
        try:
            if int(float(value)) != 1:
                return False
        except (TypeError, ValueError):
            return False
    return True


def stored_hint_text(value: object) -> str:
    """Canonical text of a B_site hint READ BACK FROM A CSV CELL.

    `str(value or "").strip()` is wrong here: bool(np.nan) is True, so
    `np.nan or ""` yields np.nan and str() turns it into the literal "nan".
    That made a blank stored hint compare unequal to a blank current hint,
    so rows predating the b_site_hint_used column - or any row with no
    master B_site at all - looked like a B-site change and got invalidated
    on migration. Blank in every form must normalise to "".
    """
    if value_is_blank(value):
        return ""
    return normalised_hint(value)


def effective_stored_b_site_hint(row) -> str:
    """The B-site definition a stored row was actually computed with.

    Rows written by Script 3 v4 predate b_site_hint_used entirely, but they
    do record B_elements_used - the elements the descriptors were genuinely
    projected onto. Reading only b_site_hint_used makes every such row look
    like it was computed with NO B-site definition, so the first v5 run
    would see ""  != "Fe", call it a scientific B-site change and mark the
    whole historical batch B_SITE_STALE / not-current. That is a migration
    artefact, not a change in the physics, and it would quietly disqualify
    the entire archive from the ML set.
    """
    explicit = stored_hint_text(row.get("b_site_hint_used"))
    if explicit:
        return explicit
    return stored_hint_text(row.get("B_elements_used"))


def settings_signature(run_settings: dict) -> str:
    """Stable text form of the run settings, stored with each attempt so an
    identical retry can be recognised as adding no information."""
    return "|".join(f"{k}={run_settings[k]}" for k in sorted(run_settings))


def normalised_hint(b_site_value) -> str:
    """Canonical form of a B_site label, for comparing what a row was parsed
    with against what the current master says."""
    symbols = parse_b_site_label(b_site_value)
    return ";".join(sorted(symbols)) if symbols else ""


def row_is_up_to_date(row: pd.Series, run_settings: dict,
                      descriptor_version: str,
                      current_signatures: Optional[dict],
                      current_b_site_hint: str = "",
                      enforce_b_site_hint: bool = False) -> bool:
    """A row may be skipped only when it is fully complete, its stored
    settings and extractor version match this run, AND the source files on
    disk are the same ones it was extracted from."""
    if not row_is_fully_complete(row):
        return False
    if str(row.get("descriptor_extractor_version", "")) != descriptor_version:
        return False
    for column, current_value in run_settings.items():
        if not values_equal(row.get(column, np.nan), current_value):
            return False
    # Changed-calculation detection. When the folder is absent now there is
    # nothing new to read, so absence alone must not trigger a pointless
    # reparse-then-protect cycle for every archived row.
    if current_signatures is not None:
        for column, current_value in current_signatures.items():
            if not values_equal(row.get(column, np.nan), current_value):
                return False
    # B-site selection is per-material, so it cannot live in run_settings.
    # If the master's B_site changed, every B-projected descriptor in this
    # row was computed for the wrong sublattice and must be recomputed.
    # Only compare when the master actually supplies an authoritative label.
    # Running without --master (or with a blank B_site) means "no new
    # definition", not "the definition changed to nothing".
    if enforce_b_site_hint:
        if effective_stored_b_site_hint(row) != (current_b_site_hint or ""):
            return False
    return True


NOT_CURRENT_LEVELS = {"B_SITE_MISMATCH", "B_SITE_STALE"}


def result_currency(result: dict) -> tuple:
    """Is a freshly applied result actually valid for the CURRENT master?

    A B_SITE_MISMATCH row parsed cleanly, but from a B-site selection that
    did not match the authoritative label - marking it current would be a
    direct contradiction. Currency therefore follows dos_completeness, not
    merely the fact that the result was accepted."""
    completeness = str(result.get("dos_completeness", "")).strip()
    if completeness in NOT_CURRENT_LEVELS:
        return 0, completeness
    return 1, ""


def current_inputs_already_attempted(row: pd.Series, signatures: dict,
                                     current_hint: str, descriptor_version: str,
                                     settings_text: str) -> bool:
    """True when the most recent attempt on this row used exactly the inputs
    we would use now. Reparsing would re-read identical bytes with identical
    settings and reach an identical conclusion, so there is nothing to learn
    - and doing it anyway rewrites latest_dos_attempt_timestamp and breaks
    idempotency, reparsing the same broken calculation forever."""
    # Signatures/version/settings must be present for the record to mean
    # anything. The B-site hint is different: "" is a perfectly valid value
    # (no master, or a master with a blank B_site), so treating blank as
    # "no record" made every partial/failed row with no B_site reparse on
    # every single run.
    required = [
        (row.get("latest_attempt_vasprun_signature"),
         signatures.get("vasprun_signature")),
        (row.get("latest_attempt_outcar_signature"),
         signatures.get("outcar_signature")),
        (row.get("latest_attempt_procar_signature"),
         signatures.get("procar_signature")),
        (row.get("latest_attempt_descriptor_version"), descriptor_version),
        (row.get("latest_attempt_settings_signature"), settings_text),
    ]
    if any(value_is_blank(stored) for stored, _ in required):
        return False  # no usable attempt record yet -> must attempt
    if "latest_attempt_b_site_hint" not in getattr(row, "index", []):
        return False
    if not all(values_equal(stored, current) for stored, current in required):
        return False
    return stored_hint_text(row.get("latest_attempt_b_site_hint")) == current_hint


def clear_script3_owned_columns(dataframe: pd.DataFrame, index,
                                owned_columns: set) -> None:
    """Blank every Script-3-owned cell of one row. Master-owned, manual and
    unknown columns are never touched. Called before writing a fresh result
    so a partial result cannot leave stale descriptors from a previous, more
    complete generation sitting beside it."""
    for column in owned_columns:
        if column == "material_id" or column not in dataframe.columns:
            continue
        ensure_object_column(dataframe, column)
        dataframe.at[index, column] = ("" if column in TEXT_LIKE_COLUMNS_SCRIPT3
                                       else np.nan)


def find_dos_directories(root: Path, pattern: str, id_regex: str) -> dict:
    """Map material_id -> DOS directory, stopping the run if two directories
    resolve to the same material_id rather than silently picking one."""
    mapping: dict = {}
    duplicates: dict = {}
    for candidate in sorted(d for d in root.glob(pattern) if d.is_dir()):
        material_id, _matched = parse_material_id(candidate.parent.name, id_regex)
        if material_id in mapping:
            duplicates.setdefault(material_id, [mapping[material_id]]).append(candidate)
            continue
        mapping[material_id] = candidate

    if duplicates:
        print("\nERROR: duplicate DOS folders found under --root - refusing to "
              "silently pick one per material_id:", file=sys.stderr)
        for material_id, paths in duplicates.items():
            print(f"  {material_id}:", file=sys.stderr)
            for path in paths:
                print(f"    {path}", file=sys.stderr)
        sys.exit("ERROR: remove or rename the extra folder(s) listed above so each "
                 "material_id maps to exactly one DOS folder, then rerun (or pass a "
                 "stricter --id-regex if the collision is a parsing artefact).")
    return mapping


def compute_row_result(dos_dir: Path, b_elements, axis_tol: float, d_window,
                       ef_window: float, metal_tol: float, id_regex: str,
                       run_settings: dict, b_site_hint=None) -> dict:
    """Defensive wrapper around process_directory(): stamps settings/version
    and guarantees a well-formed failure dict even if parsing raises."""
    try:
        result = process_directory(dos_dir, b_elements, axis_tol, d_window,
                                   ef_window, metal_tol, id_regex, b_site_hint)
    except Exception:                                              # noqa: BLE001
        material_id, _matched = parse_material_id(dos_dir.parent.name, id_regex)
        result = {"material_id": material_id,
                  "calculation_folder": dos_dir.parent.name,
                  "dos_dir": str(dos_dir), "status": "failed",
                  "error": traceback.format_exc(limit=1),
                  # Without this an unexpected exception would present a blank
                  # hint and be misread as a scientific B-site change.
                  "b_site_hint_used": normalised_hint(b_site_hint)}
        result.update(dos_source_signatures(dos_dir))
    result["descriptor_extractor_version"] = SCRIPT3_DESCRIPTOR_VERSION
    result["state_schema_version"] = SCRIPT3_STATE_SCHEMA_VERSION
    result["b_site_hint_authoritative"] = int(bool(normalised_hint(b_site_hint)))
    result.update(run_settings)
    return result


def pair_trigger_ids(existing_out_df: Optional[pd.DataFrame],
                     master_df: Optional[pd.DataFrame], dos_ids: set,
                     signatures_by_id: dict, run_settings: dict,
                     descriptor_version: str, overwrite: bool,
                     b_site_by_id: Optional[dict] = None,
                     settings_text: str = "") -> set:
    """Which material_ids need a fresh process_directory() call for THIS
    output file: existing rows that are stale/partial/failed/forced, plus
    brand-new material_ids that actually have a DOS folder to parse.

    For a master-backed output, only material_ids present in the CURRENT
    master are eligible. A historical row that has dropped out of the master
    is preserved untouched rather than reparsed - the master defines this
    pair's scope, and reparsing outside it would rewrite rows the current
    upstream table no longer claims.
    """
    trigger: set = set()
    existing_ids: set = set()
    b_site_by_id = b_site_by_id or {}
    allowed_ids = (set(master_df["material_id"].astype(str).str.strip())
                   if master_df is not None else None)

    if existing_out_df is not None:
        existing_ids = set(existing_out_df["material_id"].astype(str).str.strip())
        id_to_index = {mid: idx for idx, mid in zip(
            existing_out_df.index,
            existing_out_df["material_id"].astype(str).str.strip())}
        for material_id in existing_ids:
            if allowed_ids is not None and material_id not in allowed_ids:
                continue  # output-only historical row: preserve, never reparse
            row = existing_out_df.loc[id_to_index[material_id]]
            signatures = signatures_by_id.get(material_id)
            current_hint = normalised_hint(b_site_by_id.get(material_id))
            descriptor_hint = effective_stored_b_site_hint(row)
            acknowledged_hint = stored_hint_text(row.get("master_b_site_hint_current"))
            has_authoritative_hint = bool(current_hint) and material_id in (
                b_site_by_id or {})
            b_site_changed = has_authoritative_hint and descriptor_hint != current_hint

            if signatures is None:
                # No folder on disk -> normally nothing new to read, so skip
                # rather than run a pointless reparse-then-protect cycle for
                # every archived row. EXCEPT when the master's B_site changed:
                # the stored numbers describe a different sublattice than the
                # row claims, and that must be surfaced even though it cannot
                # be recomputed.
                already_marked_stale = (
                    str(row.get("dos_completeness", "")) == "B_SITE_STALE"
                    and acknowledged_hint == current_hint
                    and descriptor_hint != current_hint
                    and values_equal(row.get("descriptor_current_for_master"), 0))
                if already_marked_stale and not overwrite:
                    # Already invalidated against exactly this master value.
                    # Re-triggering would rewrite the attempt timestamp on
                    # every run and the output would never settle.
                    continue
                if b_site_changed or overwrite:
                    trigger.add(material_id)
                continue

            if overwrite:
                trigger.add(material_id)
                continue

            if row_is_up_to_date(row, run_settings, descriptor_version,
                                 signatures, current_hint,
                                 enforce_b_site_hint=has_authoritative_hint):
                continue

            # Not fully complete - but if the LAST attempt already used exactly
            # these bytes, this hint, this version and these settings, then
            # rerunning it cannot produce anything new. Re-reading an unchanged
            # broken vasprun.xml on every run (and rewriting the CSV each time)
            # is the difference between "resumable" and "a loop".
            # Only an attempt that ALREADY concluded "failed" or "partial"
            # can be skipped this way. If the record claims "ok" while
            # row_is_fully_complete() disagrees, the row is inconsistent
            # (hand-edited, or written by an older version) and must be
            # reparsed rather than trusted.
            if current_inputs_already_attempted(row, signatures, current_hint,
                                                descriptor_version, settings_text) \
                    and str(row.get("latest_dos_attempt_status", "")) in {
                        "failed", "partial"}:
                continue

            trigger.add(material_id)

    if master_df is not None:
        master_ids = set(master_df["material_id"].astype(str).str.strip())
        trigger |= (master_ids - existing_ids) & dos_ids
    else:
        trigger |= dos_ids - existing_ids
    return trigger


def build_pair_skeleton(master_df: Optional[pd.DataFrame],
                        existing_out_df: Optional[pd.DataFrame],
                        script3_owned: set) -> tuple:
    """Row-set and upstream columns this output starts from.

    - The existing output is the historical base truth: no row already there
      is ever dropped, even if its DOS folder is long gone.
    - Master rows not yet present are appended.
    - Master-owned columns are REFRESHED for existing rows, so a corrected
      Script-1/Script-2 value replaces the stale copy sitting in an old
      Script-3 output. A master column that collides with a Script-3-owned
      name is NOT synced - Script 3 owns that value here.

    Returns (working_dataframe, synced_master_columns, refreshed_row_ids).
    """
    if existing_out_df is not None:
        working = existing_out_df.copy()
    elif master_df is not None:
        # First run for this output: the row-set comes from the master, but a
        # master may carry a stale/renamed Script-3 column (e.g. an old
        # band_gap placeholder). Those values are not ours to trust - blank
        # them so they can only be filled by this run's own extraction.
        working = master_df.copy()
        for column in script3_owned:
            if column in working.columns and column != "material_id":
                working[column] = ("" if column in TEXT_LIKE_COLUMNS_SCRIPT3
                                   else np.nan)
    else:
        working = pd.DataFrame(columns=["material_id"])
    working["material_id"] = working["material_id"].astype(str).str.strip()

    synced_columns: set = set()
    refreshed_rows: set = set()

    if master_df is not None:
        master_local = master_df.copy()
        master_local["material_id"] = master_local["material_id"].astype(str).str.strip()

        for column in master_local.columns:
            ensure_object_column(working, column)

        existing_ids = set(working["material_id"])
        new_master_ids = set(master_local["material_id"]) - existing_ids
        if new_master_ids:
            new_rows = master_local[master_local["material_id"].isin(new_master_ids)].copy()
            new_rows = new_rows.reindex(columns=working.columns)
            # A master may still carry an old/renamed Script-3 column (e.g. a
            # stale band_gap placeholder). Only master-OWNED values may be
            # copied into a new row; Script-3 columns start empty and are
            # filled solely by this run's own extraction.
            for column in script3_owned:
                if column in new_rows.columns and column != "material_id":
                    new_rows[column] = ("" if column in TEXT_LIKE_COLUMNS_SCRIPT3
                                        else np.nan)
            working = pd.concat([working, new_rows], ignore_index=True)

        # Refresh master-owned columns on rows that already existed.
        master_indexed = master_local.set_index("material_id")
        in_master = working["material_id"].isin(master_indexed.index)
        for column in master_local.columns:
            if column == "material_id" or column in script3_owned:
                continue
            synced_columns.add(column)
            mapped = working["material_id"].map(master_indexed[column])
            before = working[column].copy()
            column_as_object = working[column].astype(object)
            column_as_object.loc[in_master] = mapped.loc[in_master]
            working[column] = column_as_object
            changed = [mid for mid, old, new in zip(working["material_id"], before,
                                                    working[column])
                       if not values_equal(old, new)]
            refreshed_rows.update(m for m in changed if m in existing_ids)
    return working.reset_index(drop=True), synced_columns, refreshed_rows


def migrate_legacy_provenance(working: pd.DataFrame, b_site_by_id: dict) -> set:
    """Backfill v5 provenance onto rows written by Script 3 v4.

    A v4 row has real, valid descriptors but none of the v5 bookkeeping:
    no b_site_hint_used, no master_b_site_hint_current, no
    descriptor_current_for_master. Left alone it looks like a row computed
    with no B-site definition at all, and the first v5 run would declare the
    entire historical batch stale and not-current - deleting nothing, but
    disqualifying all of it from the ML filter.

    B_elements_used records the elements the descriptors were actually
    projected onto, so it is a faithful reconstruction of the definition
    used. Where that matches what the current master says, the row is simply
    up to date and is marked so; legacy_b_site_provenance_inferred=1 keeps it
    visible that the provenance was reconstructed rather than re-extracted.
    Where it does NOT match, nothing is asserted - the row goes through the
    normal B-site-change path on its own merits.
    """
    for column in ("b_site_hint_used", "master_b_site_hint_current",
                   "descriptor_current_for_master", "descriptor_stale_reason",
                   "legacy_b_site_provenance_inferred", "B_elements_used",
                   "dos_completeness", "dos_quality_status", "status",
                   "state_schema_version", "b_site_hint_authoritative",
                   "legacy_descriptor_compatibility",
                   "legacy_descriptor_compatibility_basis"):
        ensure_object_column(working, column)

    migrated_ids: set = set()
    for index, material_id in zip(working.index,
                                  working["material_id"].astype(str).str.strip()):
        row = working.loc[index]
        # Only rows that actually carry a previous result.
        if str(row.get("status", "")).strip() not in {"ok", "partial"}:
            continue
        # A row is only a v4 legacy candidate if it predates the state schema
        # entirely. A blank b_site_hint_used is NOT sufficient evidence: a
        # perfectly fresh v5 row processed without an authoritative master
        # B_site legitimately has a blank hint, and migrating it would relabel
        # this run's own output as a migrated v4 row on the next run.
        if not value_is_blank(row.get("state_schema_version")):
            continue
        if not value_is_blank(row.get("b_site_hint_used")):
            continue
        inferred = stored_hint_text(row.get("B_elements_used"))
        if not inferred:
            continue

        working.at[index, "b_site_hint_used"] = inferred
        working.at[index, "legacy_b_site_provenance_inferred"] = 1
        # Make the migrated schema self-describing rather than leaving future
        # readers to infer it.
        working.at[index, "state_schema_version"] = SCRIPT3_STATE_SCHEMA_VERSION
        working.at[index, "b_site_hint_authoritative"] = int(
            bool(normalised_hint(b_site_by_id.get(material_id))))
        # These numbers were produced by an earlier extractor. The DOS/d-band/
        # O-2p/magnetism block is numerically identical between v4 and v5, but
        # the octahedral-frame columns are NOT: v4 used a 2.8 A cutoff over all
        # neighbours, v5 uses the six nearest inside 2.7 A and additionally
        # requires a complete BO6. Record that rather than let a single ML
        # table silently mix two conventions.
        # Name the actual state rather than a vague "UNVERIFIED": the DOS
        # block IS comparable (those functions are byte-identical v4->v5);
        # only the octahedral-frame columns used a different convention.
        working.at[index, "legacy_descriptor_compatibility"] = (
            "DOS_BLOCK_COMPATIBLE_OCTA_LEGACY")
        working.at[index, "legacy_descriptor_compatibility_basis"] = (
            "DOS/d-band/O-2p/magnetism identical v4->v5; octa_* used the v4 "
            "2.8A all-neighbour convention and was not recomputed")
        migrated_ids.add(material_id)

        # A v4 row also has no dos_completeness, and the downstream ML filter
        # requires it - so a migrated row would still be excluded, just via a
        # different column. Classify it from the QC flags it already carries,
        # using exactly the rule a fresh row gets (no more generous, no less).
        if value_is_blank(row.get("dos_completeness")):
            verdict = classify_completeness({
                "descriptor_source": row.get("descriptor_source"),
                "converged_electronic": row.get("converged_electronic"),
                "pdos_complete": row.get("pdos_complete"),
                "projection_complete": row.get("projection_complete"),
                "bandgap_available": row.get("bandgap_available"),
                "B_site_hint_status": row.get("B_site_hint_status"),
                "B_site_hint_missing": row.get("B_site_hint_missing"),
                "error": ""})
            working.at[index, "dos_completeness"] = verdict["dos_completeness"]
            working.at[index, "dos_quality_status"] = verdict["dos_quality_status"]
            working.at[index, "status"] = verdict["status"]

        current_hint = normalised_hint(b_site_by_id.get(material_id))
        agrees_with_master = bool(current_hint) and inferred == current_hint
        # Absence of an authoritative label is not evidence of conflict - the
        # same rule the trigger logic uses. Leaving these rows blank instead
        # made them fail the ML-ready filter for no stated reason.
        no_authoritative_label = not current_hint

        if agrees_with_master or no_authoritative_label:
            working.at[index, "master_b_site_hint_current"] = current_hint
            if value_is_blank(row.get("descriptor_current_for_master")):
                working.at[index, "descriptor_current_for_master"] = 1
                working.at[index, "descriptor_stale_reason"] = ""
    return migrated_ids


def ensure_status_columns(working: pd.DataFrame, run_settings: dict) -> pd.DataFrame:
    for column in ("status", "error", "descriptor_extractor_version",
                   "descriptor_source", "dos_quality_status", "dos_completeness"):
        ensure_object_column(working, column)
    for column in run_settings:
        ensure_object_column(working, column)
    return working


def apply_fresh_results(working: pd.DataFrame, fresh_results: dict,
                        master_df: Optional[pd.DataFrame],
                        script3_owned: set, settings_text: str = "",
                        descriptor_version: str = "") -> tuple:
    """Apply this run's fresh results onto `working`.

    Rules:
    - A result is relevant here if its material_id is already a row, or -
      when this output has no master at all - if it is a newly found DOS
      run. Otherwise it is an orphan for this pair and is left alone.
    - Before writing a SUCCESSFUL result, every Script-3-owned column of
      that row is cleared, then the fresh result is written. This is what
      stops a partial PROCAR result from leaving last generation's band_gap,
      O-2p and d-band values sitting beside it. Master, manual and unknown
      columns are never cleared.
    - A FAILED parse never destroys a fully complete row. The previous
      values stay exactly as they are and the failed refresh is recorded
      out-of-band in latest_dos_attempt_*.
    - A PARTIAL result never downgrades a fully complete row either; it is
      recorded as an attempt instead.
    """
    working = working.copy()
    id_to_index = {mid: idx for idx, mid in zip(
        working.index, working["material_id"].astype(str).str.strip())}
    # For a master-backed pair the current master defines the scope: a
    # historical output-only row is preserved but never rewritten here.
    allowed_ids = (set(master_df["material_id"].astype(str).str.strip())
                   if master_df is not None else None)

    successful_ids: set = set()
    partial_ids: set = set()
    blanked_failed_ids: set = set()
    protected: list = []
    downgrade_blocked: list = []
    stale_after_b_site_change: list = []
    semantic_replacements: list = []
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")

    for material_id, result in fresh_results.items():
        if allowed_ids is not None and material_id not in allowed_ids:
            continue
        if material_id in id_to_index:
            index = id_to_index[material_id]
        elif master_df is None:
            blank = {column: np.nan for column in working.columns}
            blank["material_id"] = material_id
            working = pd.concat(
                [working, pd.DataFrame([blank], columns=working.columns)],
                ignore_index=True)
            index = working.index[-1]
            id_to_index[material_id] = index
        else:
            continue  # orphan DOS run for this pair

        previous_row = working.loc[index]
        previously_complete = row_is_fully_complete(previous_row)
        new_status = str(result.get("status", ""))

        # "Don't downgrade a good row" is right when the new parse uses the SAME
        # scientific definition and merely failed. It is wrong when the
        # authoritative B sublattice itself changed: the stored numbers were
        # computed for a different set of B atoms, so they are not a better
        # version of this row - they are an answer to a different question.
        current_hint = stored_hint_text(result.get("b_site_hint_used"))
        previous_hint = stored_hint_text(previous_row.get("b_site_hint_used"))
        # A run without --master (or with a blank B_site) must not be able to
        # claim the scientific definition changed and overwrite a good row.
        semantic_definition_changed = (
            bool(result.get("b_site_hint_authoritative", 0))
            and current_hint != previous_hint)

        def mark_currency(is_current: int, reason: str) -> None:
            """Record whether this row's descriptors are valid for the CURRENT
            master definition, why not if they are not, and WHICH current
            definition has been acknowledged.

            master_b_site_hint_current is deliberately separate from
            b_site_hint_used: the latter must keep naming the definition the
            stored numbers were computed with (provenance), while the former
            records that we have already seen and handled the master's new
            value. Without the split, an invalidated row compares its old
            hint against the new master forever and is re-invalidated (and
            rewritten) on every single run."""
            for column, value in (("descriptor_current_for_master", is_current),
                                  ("descriptor_stale_reason", reason),
                                  ("master_b_site_hint_current", current_hint)):
                ensure_object_column(working, column)
                working.at[index, column] = value

        def record_attempt(status_text: str, reason: str) -> None:
            """Record the outcome AND the exact inputs that produced it, so a
            later run can tell 'we already tried precisely this' from 'the
            inputs changed and it is worth trying again'."""
            for column, value in (
                    ("latest_dos_attempt_status", status_text),
                    ("latest_dos_attempt_error", reason),
                    ("latest_dos_attempt_timestamp", timestamp),
                    ("latest_attempt_vasprun_signature",
                     result.get("vasprun_signature", "missing")),
                    ("latest_attempt_outcar_signature",
                     result.get("outcar_signature", "missing")),
                    ("latest_attempt_procar_signature",
                     result.get("procar_signature", "missing")),
                    ("latest_attempt_b_site_hint", current_hint),
                    ("latest_attempt_descriptor_version", descriptor_version),
                    ("latest_attempt_settings_signature", settings_text)):
                ensure_object_column(working, column)
                working.at[index, column] = value

        if new_status == "ok":
            clear_script3_owned_columns(working, index, script3_owned)
            for column, value in result.items():
                ensure_object_column(working, column)
                working.at[index, column] = value
            is_current, stale_reason = result_currency(result)
            mark_currency(is_current, stale_reason)
            record_attempt("ok", "")
            successful_ids.add(material_id)

        elif new_status == "partial":
            if previously_complete and not semantic_definition_changed:
                # Same B sublattice, merely a worse read this time: keep the
                # full previous result rather than trading it for a fallback.
                downgrade_blocked.append(
                    (material_id, str(result.get("error", "partial result"))))
                ensure_object_column(working, "master_b_site_hint_current")
                working.at[index, "master_b_site_hint_current"] = current_hint
                record_attempt("partial", str(result.get("error", "")))
            else:
                clear_script3_owned_columns(working, index, script3_owned)
                for column, value in result.items():
                    ensure_object_column(working, column)
                    working.at[index, column] = value
                is_current, stale_reason = result_currency(result)
                mark_currency(is_current, stale_reason)
                record_attempt("partial", str(result.get("error", "")))
                partial_ids.add(material_id)
                if semantic_definition_changed and previously_complete:
                    semantic_replacements.append(
                        (material_id, previous_hint or "(none)", current_hint or "(none)"))

        else:  # failed
            reason = str(result.get("error", "unknown failure"))
            if previously_complete or str(previous_row.get("status", "")) == "partial":
                if semantic_definition_changed:
                    # Nothing could be recomputed for the NEW B sublattice
                    # (usually the folder is gone), so the historical numbers
                    # are kept - but they describe the old definition and must
                    # not stay silently usable. Flag, don't delete.
                    ensure_object_column(working, "status")
                    working.at[index, "status"] = "partial"
                    working.at[index, "dos_completeness"] = "B_SITE_STALE"
                    working.at[index, "dos_quality_status"] = "B_SITE_STALE"
                    mark_currency(0, f"B_SITE_CHANGED_SOURCE_UNAVAILABLE:"
                                     f"{previous_hint or '(none)'}->"
                                     f"{current_hint or '(none)'}")
                    stale_after_b_site_change.append(
                        (material_id, previous_hint or "(none)", current_hint or "(none)"))
                    record_attempt("failed", reason)
                else:
                    protected.append((material_id, reason))
                    # Keep descriptor provenance untouched, but acknowledge the
                    # attempt so an unchanged broken source is not re-read on
                    # every future run.
                    ensure_object_column(working, "master_b_site_hint_current")
                    working.at[index, "master_b_site_hint_current"] = current_hint
                    record_attempt("failed", reason)
            else:
                clear_script3_owned_columns(working, index, script3_owned)
                for column, value in result.items():
                    if column == "material_id":
                        continue
                    ensure_object_column(working, column)
                    working.at[index, column] = value
                if "status" not in result:
                    working.at[index, "status"] = "failed"
                mark_currency(0, "REFRESH_FAILED")
                record_attempt("failed", reason)
                blanked_failed_ids.add(material_id)

    return working, {"successful_ids": successful_ids,
                     "partial_ids": partial_ids,
                     "blanked_failed_ids": blanked_failed_ids,
                     "protected": protected,
                     "downgrade_blocked": downgrade_blocked,
                     "stale_after_b_site_change": stale_after_b_site_change,
                     "semantic_replacements": semantic_replacements}


# ==========================================================================
# CLI
# ==========================================================================
SUMMARY_COLS = ["band_gap", "d_band_centre_occ_vs_Ef", "d_band_width_full",
                "d_band_filling_electrons", "occupied_d_fraction",
                "total_DOS_at_EF_per_atom", "B_d_DOS_at_EF", "O_p_DOS_at_EF",
                "d_p_DOS_overlap_cosine", "charge_transfer_energy_occ",
                "charge_transfer_energy", "global_eg_occupancy",
                "global_t2g_occupancy", "B_magnetic_moment", "B_mag_abs_mean",
                "total_magnetization", "O_2p_band_centre_vs_Ef"]


def numeric(series: pd.Series) -> pd.Series:
    """Coerce to numeric. Needed because restore_original_formatting keeps
    untouched cells as their original TEXT, so a raw `== 0` comparison on a
    flag column silently matches nothing."""
    return pd.to_numeric(series, errors="coerce")


def print_dataset_summary(df: pd.DataFrame) -> None:
    """Census over the FINAL merged table for one output, so it reflects the
    whole dataset rather than just this run's freshly parsed slice."""
    if "status" not in df.columns:
        return
    status = df["status"].astype(str)
    ok = status.eq("ok")
    partial = status.eq("partial")
    # Must be the SAME predicate as the documented downstream filter, term for
    # term. classify_completeness() already prevents an unknown source from
    # reaching FULL, so the source check is redundant in normal operation - but
    # a hand-edited or damaged CSV could otherwise make this printed count
    # disagree with what the ML filter actually selects, which is exactly the
    # kind of quiet mismatch this whole script exists to prevent.
    ml_ready = (ok
                & df.get("descriptor_source", pd.Series("", index=df.index))
                  .astype(str).eq(FULL_DESCRIPTOR_SOURCE)
                & df.get("dos_completeness", pd.Series("", index=df.index))
                  .astype(str).eq("FULL"))
    if "descriptor_current_for_master" in df.columns:
        ml_ready = ml_ready & numeric(df["descriptor_current_for_master"]).eq(1)
    print(f"    dataset: {int(ok.sum())} ok / {int(partial.sum())} partial / "
          f"{len(df)} rows")
    print(f"    ML-ready (ok + FULL + current): {int(ml_ready.sum())}")
    if "legacy_b_site_provenance_inferred" in df.columns:
        legacy_mask = numeric(df["legacy_b_site_provenance_inferred"]).eq(1)
        n_legacy = int(legacy_mask.sum())
        if n_legacy:
            print(f"      of which legacy v4 rows:    "
                  f"{int((ml_ready & legacy_mask).sum())}"
                  f"  (of {n_legacy} migrated; octa_* on the v4 convention - "
                  f"see legacy_descriptor_compatibility)")
    usable = ok | partial
    # Do not average over rows this script has itself declared invalid for the
    # current master (B_SITE_STALE / B_SITE_MISMATCH): reporting their numbers
    # as dataset statistics contradicts the row-level verdict.
    if "descriptor_current_for_master" in df.columns:
        # .ne(0) would keep NaN rows (NaN != 0 is True in pandas), i.e. rows
        # whose currency is unknown. Only rows explicitly known to be current
        # belong in the printed statistics.
        usable = usable & numeric(df["descriptor_current_for_master"]).eq(1)
    if not usable.any():
        print("    (no rows currently valid for this master)")
        return

    print(f"\n    {'descriptor':<28s} {'mean':>8s} {'min':>8s} {'max':>8s} {'NaN':>5s}")
    for col in SUMMARY_COLS:
        if col in df:
            s = numeric(df.loc[usable, col])
            if s.notna().any():
                print(f"    {col:<28s} {s.mean():8.3f} {s.min():8.3f} "
                      f"{s.max():8.3f} {s.isna().sum():5d}")

    print()
    if "is_metal" in df:
        print(f"    gapped (31-33 uninformative):   "
              f"{int((numeric(df.loc[usable, 'is_metal']) == 0).sum())}")
    if "is_half_metal" in df:
        print(f"    half-metallic:                  "
              f"{int((numeric(df.loc[usable, 'is_half_metal']) == 1).sum())}")
    if "octa_frame_ok" in df:
        print(f"    tilted octahedra (35/36 mixed): "
              f"{int((numeric(df.loc[usable, 'octa_frame_ok']) == 0).sum())}")
    if "dos_quality_status" in df:
        unconv = int(df.loc[usable, "dos_quality_status"].astype(str)
                     .eq("UNCONVERGED").sum())
        print(f"    electronically UNCONVERGED:     {unconv}"
              + ("   <- exclude these downstream" if unconv else ""))
    if "descriptor_source" in df:
        n_fallback = int(df.loc[usable, "descriptor_source"].astype(str)
                         .eq("PROCAR_FALLBACK").sum())
        print(f"    PROCAR fallback (partial rows): {n_fallback}")
    if "descriptor_current_for_master" in df:
        not_current = int((numeric(df["descriptor_current_for_master"]) == 0).sum())
        print(f"    NOT current for master:         {not_current}"
              + ("   <- exclude these downstream" if not_current else ""))
    if "dos_completeness" in df:
        for level in ("B_SITE_MISMATCH", "B_SITE_STALE"):
            n = int(df["dos_completeness"].astype(str).eq(level).sum())
            if n:
                print(f"    {level:<31s} {n}")
    if "octa_frame_complete" in df:
        incomplete = int((numeric(df.loc[usable, "octa_frame_complete"]) == 0).sum())
        print(f"    incomplete BO6 (frame invalid): {incomplete}")
    if "b_elements_fallback" in df:
        print(f"    B-site fell back from master:   "
              f"{int((numeric(df.loc[usable, 'b_elements_fallback']) == 1).sum())}")
    if "d_weight_missing_fraction" in df:
        f = numeric(df.loc[usable, "d_weight_missing_fraction"])
        if f.notna().any():
            print(f"    d weight outside window:        median {f.median():.3f}, "
                  f"max {f.max():.3f}  ({int((f > 0.05).sum())} rows > 5%)")
    for flag, label in (("pdos_complete", "PDOS incomplete (LORBIT?)"),
                        ("projection_complete", "O-p projection incomplete"),
                        ("magnetization_available", "no OUTCAR magnetisation"),
                        ("total_magnetization_available", "no cell total magnetisation"),
                        ("bandgap_available", "no band gap")):
        if flag in df:
            print(f"    {label:<31s} {int((numeric(df.loc[usable, flag]) == 0).sum())}")

    # Magnetism census. Zero-moment cells are a real chemical class here
    # (Ni4+, square-planar Cu3+, low-spin Co3+, compensated AFMs), so print
    # the count explicitly: if it ever reads 0 alongside a pile of NaNs, the
    # v3 falsy-zero bug is back.
    if "total_magnetization" in df:
        tm = numeric(df.loc[usable, "total_magnetization"])
        n_zero, n_nan = int((tm.abs() < 1e-6).sum()), int(tm.isna().sum())
        print(f"\n    non-magnetic cells (|M| < 1e-6):  {n_zero}")
        print(f"    total magnetisation unknown:      {n_nan}")
        if n_nan and "total_magnetization_available" in df:
            avail = numeric(df.loc[usable, "total_magnetization_available"])
            unexplained = int(((avail == 1) & tm.isna()).sum())
            if unexplained:
                print(f"[!] {unexplained} row(s) flagged available but still NaN "
                      f"-- inspect before using the column")


def process_pair(master_path, out_path, master_df, existing_out_df,
                 existing_out_raw, fresh_results, run_settings,
                 signatures_by_id, dry_run, drop_stale,
                 b_site_by_id=None) -> None:
    print(f"\n[*] {out_path.name}  <-  "
          + (master_path.name if master_path else "descriptors only")
          + ("   (DRY RUN)" if dry_run else ""))

    existing_ids = (set(existing_out_df["material_id"].astype(str).str.strip())
                    if existing_out_df is not None else set())

    working, synced_columns, refreshed_rows = build_pair_skeleton(
        master_df, existing_out_df, SCRIPT3_OWNED_COLUMNS)
    working = ensure_status_columns(working, run_settings)
    migrated_ids = migrate_legacy_provenance(working, b_site_by_id or {})
    if migrated_ids:
        print(f"    migrated legacy v4 provenance for {len(migrated_ids)} row(s) "
              f"(B_elements_used -> b_site_hint_used)")
    validate_material_id_column(working, f"combined table for {out_path}")

    working, stats = apply_fresh_results(
        working, fresh_results, master_df, SCRIPT3_OWNED_COLUMNS,
        settings_signature(run_settings), SCRIPT3_DESCRIPTOR_VERSION)
    successful_ids = stats["successful_ids"]
    partial_ids = stats["partial_ids"]
    blanked_failed_ids = stats["blanked_failed_ids"]
    protected = stats["protected"]
    downgrade_blocked = stats["downgrade_blocked"]
    stale_after_b_site_change = stats["stale_after_b_site_change"]
    semantic_replacements = stats["semantic_replacements"]
    touched_ids = successful_ids | partial_ids | blanked_failed_ids
    # A protected/blocked row still gets latest_dos_attempt_* written, so its
    # stored text must not be restored verbatim over the new attempt record.
    attempted_ids = (touched_ids | {m for m, _ in protected}
                     | {m for m, _ in downgrade_blocked}
                     | {m for m, _, _ in stale_after_b_site_change})

    # Old text is restored for rows this run did not touch (formatting
    # preservation) and for manual/unknown columns everywhere; columns just
    # refreshed from the master are skipped so the sync is not undone.
    # Migrated rows are NOT unchanged. Restoring their original text would put
    # back the very blank provenance cells migration just filled in - leaving
    # legacy_b_site_provenance_inferred=1 next to no inferred provenance, and
    # the row still failing the ML-ready filter.
    working = restore_original_formatting(
        working, existing_out_raw,
        unchanged_ids=existing_ids - attempted_ids,
        script3_owned=SCRIPT3_OWNED_COLUMNS,
        skip_columns=synced_columns,
        migrated_ids=migrated_ids)

    if master_df is not None:
        master_cols = [c for c in master_df.columns if c != "material_id"]
        stale = [c for c in master_cols
                 if c in working.columns and working[c].isna().all()]
        if stale:
            if drop_stale:
                working = working.drop(columns=stale)
                print(f"    dropped {len(stale)} stale all-NaN placeholder column(s): {stale}")
            else:
                print(f"[!] {len(stale)} column(s) entirely NaN after the merge: {stale}")
                print("    -> likely renamed placeholders. Re-run with --drop-stale.")

    validate_material_id_column(working, f"final table for {out_path}")
    would_change = existing_out_df is None or not tables_equal(working, existing_out_df)

    orphans = []
    if master_df is not None:
        master_ids = set(master_df["material_id"].astype(str).str.strip())
        orphans = sorted(set(fresh_results) - master_ids - existing_ids)
        represented = len(master_ids & set(working["material_id"]))
        print(f"    master rows represented in output       : {represented} / {len(master_ids)}")

    # Count only rows whose SOURCE FILES actually differ from what they were
    # extracted from - not every reparsed row (version bumps, setting changes,
    # partial/failed status, --overwrite and B_site changes all trigger
    # reparses too, and lumping them together made this number meaningless).
    changed_signature_ids = []
    if existing_out_df is not None:
        existing_indexed = existing_out_df.copy()
        existing_indexed["material_id"] = (
            existing_indexed["material_id"].astype(str).str.strip())
        existing_indexed = existing_indexed.set_index("material_id")
        for material_id in sorted(existing_ids & set(fresh_results)):
            current = signatures_by_id.get(material_id)
            if current is None or material_id not in existing_indexed.index:
                continue
            old_row = existing_indexed.loc[material_id]
            if any(not values_equal(old_row.get(column, np.nan), value)
                   for column, value in current.items()):
                changed_signature_ids.append(material_id)

    new_ids = set(working["material_id"]) - existing_ids
    # A row can be BOTH synchronised from the master and reparsed; subtracting
    # the two counts separately double-counted it and drove the total negative
    # (previously hidden behind max(..., 0) rather than fixed).
    changed_existing_ids = (attempted_ids | refreshed_rows | migrated_ids) & existing_ids
    preserved = len(existing_ids) - len(changed_existing_ids)

    print(f"    existing rows preserved unchanged       : {preserved}")
    print(f"    existing rows synchronised from master  : {len(refreshed_rows)}")
    print(f"    legacy rows migrated (v4 provenance)    : {len(migrated_ids)}")
    print(f"    existing rows reparsed successfully     : {len(successful_ids & existing_ids)}")
    print(f"    existing rows reparsed partially        : {len(partial_ids & existing_ids)}")
    print(f"    existing rows w/ protected failed refresh: {len(protected)}")
    print(f"    partial results blocked (no downgrade)  : {len(downgrade_blocked)}")
    print(f"    rows invalidated by a B_site change     : {len(stale_after_b_site_change)}")
    print(f"    rows replaced after a B_site change     : {len(semantic_replacements)}")
    print(f"    new material IDs appended               : {len(new_ids)}")
    print(f"    new DOS folders not in this master      : {len(orphans)}")
    print(f"    failed calculations this run            : {len(blanked_failed_ids)}")
    print(f"    partial PROCAR/unconverged this run     : {len(partial_ids)}")
    print(f"    rows reparsed due to changed sources    : {len(changed_signature_ids)}")
    print(f"    duplicate IDs / folders                 : none (run stops otherwise)")
    print(f"    would be modified                       : "
          f"{'yes' if would_change else 'no'} ({out_path})")
    print(f"    final rows x columns                    : "
          f"{working.shape[0]} x {working.shape[1]}")

    for material_id, reason in protected:
        print(f"      PROTECTED {material_id}: refresh failed ({str(reason)[:90]}); "
              f"previous valid values kept")
    for material_id, reason in downgrade_blocked:
        print(f"      NO-DOWNGRADE {material_id}: only a partial result available "
              f"({str(reason)[:70]}); full previous row kept")
    for material_id, old_hint, new_hint in stale_after_b_site_change:
        print(f"      B_SITE-STALE {material_id}: master B_site {old_hint} -> "
              f"{new_hint} but no DOS folder to recompute from; previous numbers "
              f"kept, marked descriptor_current_for_master=0")
    for material_id, old_hint, new_hint in semantic_replacements:
        print(f"      B_SITE-REPLACED {material_id}: {old_hint} -> {new_hint}; "
              f"previous full result superseded (different sublattice)")
    if orphans:
        print(f"      orphan DOS runs (not in this master): {orphans[:5]}"
              + (" ..." if len(orphans) > 5 else ""))

    print_dataset_summary(working)

    if dry_run:
        return

    if would_change:
        backup = backup_existing_file(out_path)
        if backup:
            print(f"    backed up existing file to: {backup}")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_csv(working, out_path)
        print(f"[*] written: {out_path}  ({working.shape[0]} rows, {working.shape[1]} cols)")
    else:
        print(f"[*] unchanged - not rewritten: {out_path}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--pattern", default="**/dos")
    ap.add_argument("--b-elements", nargs="+", default=list(DEFAULT_B),
                    help="fallback B-site elements, used only when the master "
                         "B_site label is missing or absent from the cell")
    ap.add_argument("--axis-tol", type=float, default=15.0,
                    help="max BO6 B-O bond deviation from a Cartesian axis, deg (default 15)")
    ap.add_argument("--d-window", nargs=2, type=float, default=(-10.0, 5.0),
                    metavar=("LO", "HI"),
                    help="d-band window relative to E_F, eV (default -10 5); "
                         "must be identical across the dataset")
    ap.add_argument("--ef-window", type=float, default=0.2,
                    help="half-width for the DOS-at-E_F average, eV (default 0.2)")
    ap.add_argument("--metal-tol", type=float, default=0.02,
                    help="gaps below this count as metallic, eV (default 0.02)")
    ap.add_argument("--id-regex", default=DEFAULT_ID_REGEX,
                    help=r"regex whose first group is the material_id (default '^(mp-\d+)')")
    ap.add_argument("--master", type=Path, action="append", default=None,
                    help="CSV to merge descriptors into, matched on material_id. "
                         "Repeatable; pair each --master with an --out, in order.")
    ap.add_argument("--drop-stale", action="store_true",
                    help="drop master columns left entirely NaN by the merge")
    ap.add_argument("--out", required=True, type=Path, action="append",
                    help="output CSV. Repeatable; the i-th --out is written from the "
                         "i-th --master. Existing files are read first and updated "
                         "incrementally - see the module docstring.")
    ap.add_argument("--overwrite", action="store_true",
                    help="force a reparse attempt for every existing row. A fully "
                         "complete row is still never blanked by a failed or partial "
                         "result - it is reported as PROTECTED instead.")
    ap.add_argument("--dry-run", action="store_true",
                    help="parse and merge in memory and print the full report, but "
                         "write no CSV, create no backup and change no file")
    args = ap.parse_args()

    if not args.root.is_dir():
        ap.error(f"--root is not a directory: {args.root}")
    if float(args.d_window[0]) >= float(args.d_window[1]):
        ap.error("--d-window LO must be smaller than HI")
    if args.ef_window <= 0:
        ap.error("--ef-window must be positive")
    if args.axis_tol < 0:
        ap.error("--axis-tol must be nonnegative")
    if args.metal_tol < 0:
        ap.error("--metal-tol must be nonnegative")
    if args.master and len(args.master) != len(args.out):
        ap.error(f"--master given {len(args.master)} time(s) but --out given "
                 f"{len(args.out)} time(s); they must be paired one-to-one")
    if not args.master and len(args.out) > 1:
        ap.error("multiple --out given without --master; nothing distinguishes the outputs")

    b_elements = tuple(args.b_elements)
    d_window = (float(args.d_window[0]), float(args.d_window[1]))

    dos_directories = find_dos_directories(args.root, args.pattern, args.id_regex)
    print(f"[*] {len(dos_directories)} DOS director"
          f"{'y' if len(dos_directories) == 1 else 'ies'} found under "
          f"{args.root}/{args.pattern}")
    if not dos_directories:
        print(f"[!] no directories matched {args.root}/{args.pattern} - continuing with "
              f"whatever each --out already holds", file=sys.stderr)

    signatures_by_id = {mid: dos_source_signatures(d)
                        for mid, d in dos_directories.items()}

    run_settings = {"d_window_lo": d_window[0], "d_window_hi": d_window[1],
                    "ef_window": args.ef_window, "metal_tol": args.metal_tol,
                    "axis_tol_used": args.axis_tol,
                    "b_elements_config": ",".join(sorted(b_elements)),
                    "id_regex_used": args.id_regex}

    pairs = (list(zip(args.master, args.out)) if args.master
             else [(None, o) for o in args.out])
    dos_id_set = set(dos_directories)

    # Load every pair first, so one shared parsing pass can serve them all.
    pair_states, global_trigger_ids, b_site_by_id = [], set(), {}
    for master_path, out_path in pairs:
        master_df = None
        if master_path is not None:
            master_df = pd.read_csv(master_path, dtype={"material_id": str})
            validate_material_id_column(master_df, str(master_path))
            if "B_site" in master_df.columns:
                for _, r in master_df.iterrows():
                    mid = str(r["material_id"]).strip()
                    if value_is_blank(r["B_site"]):
                        continue
                    new_hint = normalised_hint(r["B_site"])
                    if mid in b_site_by_id:
                        # One shared parse serves every pair, so two masters
                        # disagreeing about the B sublattice cannot be
                        # resolved by silently keeping whichever was read
                        # first - the wrong pair would get wrong descriptors.
                        old_hint = normalised_hint(b_site_by_id[mid])
                        if old_hint != new_hint:
                            sys.exit(
                                f"ERROR: conflicting B_site definitions for {mid} "
                                f"across --master files: '{old_hint}' vs "
                                f"'{new_hint}' (from {master_path}). Reconcile "
                                f"the masters before rerunning.")
                    else:
                        b_site_by_id[mid] = r["B_site"]

        existing_out_df = load_existing_table(out_path, str(out_path))
        existing_out_raw = (pd.read_csv(out_path, dtype=str, keep_default_na=False)
                            if out_path.exists() else None)
        pair_states.append({"master_path": master_path, "out_path": out_path,
                            "master_df": master_df,
                            "existing_out_df": existing_out_df,
                            "existing_out_raw": existing_out_raw})
    # Trigger selection happens only after every master has been read, so the
    # per-material B_site hints are complete and a changed hint is detected.
    for state in pair_states:
        global_trigger_ids |= pair_trigger_ids(
            state["existing_out_df"], state["master_df"], dos_id_set,
            signatures_by_id, run_settings, SCRIPT3_DESCRIPTOR_VERSION,
            args.overwrite, b_site_by_id, settings_signature(run_settings))

    print(f"[*] {len(global_trigger_ids)} material(s) require (re)parsing this run "
          f"(d-window E_F{d_window[0]:+g} .. E_F{d_window[1]:+g} eV, "
          f"DOS(E_F) half-width {args.ef_window} eV)")

    # One parse per material_id, shared by every pair that needs it.
    fresh_results: dict = {}
    ordered = sorted(global_trigger_ids)
    for k, material_id in enumerate(ordered, 1):
        dos_dir = dos_directories.get(material_id)
        if dos_dir is None:
            result = {"material_id": material_id, "status": "failed",
                      "error": ("no dos/ folder found under --root for this material "
                                "(calculation not run yet, removed, or not uploaded)"),
                      "descriptor_extractor_version": SCRIPT3_DESCRIPTOR_VERSION,
                      # current authoritative hint, so a B_site change can be
                      # detected even though nothing could be recomputed
                      "b_site_hint_used": normalised_hint(
                          b_site_by_id.get(material_id)),
                      "state_schema_version": SCRIPT3_STATE_SCHEMA_VERSION,
                      "b_site_hint_authoritative": int(bool(
                          normalised_hint(b_site_by_id.get(material_id))))}
            result.update(dos_source_signatures(None))
            result.update(run_settings)
        else:
            result = compute_row_result(dos_dir, b_elements, args.axis_tol, d_window,
                                        args.ef_window, args.metal_tol, args.id_regex,
                                        run_settings, b_site_by_id.get(material_id))
        fresh_results[material_id] = result
        if k % 25 == 0 or k == len(ordered):
            print(f"    {k}/{len(ordered)} (re)parsed")

    if fresh_results:
        n_ok = sum(1 for r in fresh_results.values() if r.get("status") == "ok")
        n_part = sum(1 for r in fresh_results.values() if r.get("status") == "partial")
        print(f"\n[*] this run: {n_ok} ok / {n_part} partial / "
              f"{len(fresh_results) - n_ok - n_part} failed")
        failed = [(m, r.get("error", "")) for m, r in fresh_results.items()
                  if r.get("status") not in ("ok", "partial")]
        if failed:
            print("\n[!] failures this run:")
            for m, e in failed:
                print(f"    {m}: {str(e)[:110]}")

    for state in pair_states:
        process_pair(master_path=state["master_path"], out_path=state["out_path"],
                     master_df=state["master_df"],
                     existing_out_df=state["existing_out_df"],
                     existing_out_raw=state["existing_out_raw"],
                     fresh_results=fresh_results, run_settings=run_settings,
                     signatures_by_id=signatures_by_id,
                     dry_run=args.dry_run, drop_stale=args.drop_stale,
                     b_site_by_id=b_site_by_id)

    if args.dry_run:
        print("\n[*] DRY RUN complete - no file was written, backed up or changed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
