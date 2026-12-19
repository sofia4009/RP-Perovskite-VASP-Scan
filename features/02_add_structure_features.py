#!/usr/bin/env python3
# coding: utf-8
"""
Script 2 - RP Perovskite Structural Feature Engineering (corrected)
===================================================================

Reads the final relaxed SCAN structure of each material and appends
15 structural descriptors to the output of Script 1.

Expected DFT directory layout
-----------------------------
<dft_base>/                      <- passed with --base
    [batch_001 Done/]            <- optional; any nesting is accepted
        mp-123456_Formula/
            dos/POSCAR           <- the structure this script reads
            dos/vasprun.xml      <- read by Script 3
            [optimization/]      <- optional

Material folders are located by a depth-agnostic search for directories
named mp-<digits> (optionally followed by _<formula>), so the mp-* folders
may sit directly under the base directory or inside batch folders with any
name. A folder is only accepted if it contains a dos/ or optimization/
subdirectory.

Structure-file priority
-----------------------
1. dos/POSCAR
2. dos/vasprun.xml
3. optimization/CONTCAR
4. optimization/vasprun.xml

Using dos/POSCAR ensures that the structural descriptors (Script 2) and
the electronic descriptors derived from the DOS calculation (Script 3)
are generated from the same relaxed geometry, PROVIDED the DOS run is a
static continuation of the optimization (POSCAR copied from the final
CONTCAR; NSW=0, IBRION=-1).

The DOS sources are tried first, and dos/vasprun.xml before the
optimization files, so that if dos/POSCAR is missing the next-best source
is still the geometry the DOS run actually used. The optimization entries
are kept only as a safety net; if the optimization CONTCARs are not kept
alongside the DOS runs, every row is read from dos/.

Optional consistency check (--check-dos-consistency, OFF by default)
--------------------------------------------------------------------
If the optimization CONTCARs ARE available, this flag compares dos/POSCAR
against optimization/CONTCAR and records
dos_poscar_matches_opt_contcar_flag and max_dos_vs_opt_displacement_A,
catching the failure mode where an unrelaxed POSCAR was copied into dos/
by mistake. It is off by default because the CONTCARs are often not kept with the
DOS runs: with nothing to compare against it could only emit NaN
columns. It never rejects a row - it only records metadata.

Input : 2_RP_perovskites_TM_MAG.csv   (needs material_id, B_site)
Output: 3_RP_perovskites_TM_MAG.csv

Descriptors (13-27)
-------------------
13. mean_in_plane_lattice_length_A   mean of the two in-plane lattice lengths
                                    (equals crystallographic a for tetragonal
                                    RP; equals (a+b)/2 if a != b)
14. lattice_c_A                     stacking-axis lattice length
15. c_over_mean_in_plane_lattice    (14) / (13)
16. volume_per_formula_unit_A3
17. density_g_cm3
18. mean_in_plane_B_O_distance_A
19. mean_apical_B_O_distance_A
20. apical_to_in_plane_B_O_ratio
21. std_B_O_distance_A
22. octahedral_distortion_index      mean of (1/6) sum[((d_i-d_mean)/d_mean)^2]
23. mean_in_plane_B_O_B_angle_deg
24. mean_out_of_plane_B_O_B_angle_deg
25. effective_octahedral_tilt_deg   (180 - mean B-O-B angle)/2
26. B_site_coordination_number      adaptive gap method, mean over B atoms
27. B_plane_interlayer_spacing_A    largest periodic B-plane gap along c

Key geometric conventions
-------------------------
- The RP stacking axis is auto-detected as the LONGEST lattice vector by
  default; it can be forced with --stacking-axis a|b|c. A strong warning
  is printed when the two longest lengths differ by <2% (primitive or
  body-centred cells), where auto-detection may be unreliable.
- effective_octahedral_tilt_deg = (180 - mean B-O-B angle)/2 is an
  EFFECTIVE geometric tilt descriptor. It equals the crystallographic
  tilt only for single-axis Glazer rotations; for mixed tilt systems
  (a-a-c+, a-a-c0, ...) it is a rotationally averaged proxy.
- B_plane_interlayer_spacing_A is the largest periodic separation
  between adjacent B-site planes along the stacking axis. It is a
  reproducible RP interlayer/slab-separation proxy, NOT the true
  AO rock-salt block thickness.
- --symmetrize is a SENSITIVITY TEST, not a production setting, and is
  off by default. The geometry optimizations were run with ISYM=0, so
  symmetry-breaking distortions in the relaxed structures (Jahn-Teller,
  magnetostructural, octahedral tilting) are physical results, not
  numerical noise. Refining them away would also break the very property
  that motivates reading dos/POSCAR: the structural descriptors would no
  longer describe the geometry the DOS calculation used. Run the
  production dataset with symmetrized_flag = 0. It is also NOT the fix
  for stacking-axis ambiguity - use --stacking-axis for that.
  symmetrized_flag = 0 -> descriptors match the DOS geometry exactly.
  symmetrized_flag = 1 -> descriptors come from a symmetry-refined
                          derivative of the DOS geometry.
- Users working on unusual systems (very large cations, strongly
  distorted octahedra) can override the bonding cutoff with
  --max-bo-distance.

QC generations and how to upgrade an existing dataset
-----------------------------------------------------
STRUCTURE_FEATURIZER_VERSION is 2.1.0, which introduced the HIGH_CN check.
Because a new check cannot retroactively test old rows, a v2.0.0 "OK" and a
v2.1.0 "OK" would otherwise be indistinguishable while meaning different
things. Two columns record which generation a row belongs to:

    structure_qc_schema_version   check set the row was tested under
    high_cn_qc_available          1 = HIGH_CN was applied to this row
                                  0 = it could not be re-tested

Just rerun the script; the version bump makes every existing row stale, so
no --overwrite is needed:
  * structure folder available  -> recomputed under 2.1.0,
                                   high_cn_qc_available = 1
  * structure folder gone       -> descriptors PRESERVED untouched, but
                                   high_cn_qc_available = 0, because the new
                                   check genuinely was not applied

A strict structural filter is therefore:

    clean = (df["structure_quality_flag"].eq("OK")
             & df["structure_qc_schema_version"].eq(STRUCTURE_QC_SCHEMA_VERSION)
             & pd.to_numeric(df["high_cn_qc_available"],
                             errors="coerce").eq(1))

Use --dry-run first and confirm how many historical materials still have
structure folders: any that do not will keep their descriptors but stay at
high_cn_qc_available = 0 until their folders are restored.

Quality flag
------------
Each row receives a structure_quality_flag:
    OK                all B atoms have complete BO6 octahedra and at
                      least one B-O-B bridge angle was measured
    LOW_CN            one or more B atoms had fewer than six oxygen
                      neighbours within the cutoff; those B atoms are
                      EXCLUDED from octahedral statistics (descriptors
                      come from the complete octahedra only)
    HIGH_CN           one or more B atoms had MORE THAN SIX oxygen
                      neighbours inside --max-bo-distance. Unlike LOW_CN
                      they are still INCLUDED: descriptors are computed
                      from the nearest six, and the row is flagged because
                      additional accepted neighbours were discarded, so the
                      tilt/distortion values describe an idealised BO6
                      rather than the full local environment. Treat it as a
                      QC warning requiring inspection, not a structural
                      classification - a weak seventh contact inside a
                      generous cutoff does not establish formal
                      seven-coordinate chemistry. See
                      number_of_high_coordination_B_atoms. Worth checking
                      for large-cell Jahn-Teller Mn3+/Cu2+ and for A-site
                      environments misassigned as B.
    NO_BRIDGE         no B-O-B bridge angle could be measured (angle
                      and tilt descriptors are NaN)
    LOW_CN,NO_BRIDGE  more than one condition (flags are comma-joined in
                      the order LOW_CN, HIGH_CN, NO_BRIDGE)
    FAILED: <reason>  no descriptors could be computed
structure_quality_flag == "OK" is NO LONGER sufficient on its own: a
historical row can be flagged OK yet never have been tested for HIGH_CN.
The clean ML training subset is

    clean = (df["structure_quality_flag"].eq("OK")
             & df["structure_qc_schema_version"].eq(STRUCTURE_QC_SCHEMA_VERSION)
             & pd.to_numeric(df["high_cn_qc_available"],
                             errors="coerce").eq(1))

which keeps every flagged row in the table while selecting only those
verified under the current check set.

Metadata columns (NOT ML features - drop these from the feature matrix)
----------------------------------------------------------------------
number_of_B_atoms                total B atoms in the cell
number_of_high_coordination_B_atoms  B atoms with MORE THAN SIX oxygen
                                 neighbours inside --max-bo-distance
                                 (descriptors still taken from the nearest
                                 six). NOTE: this is the accepted-neighbour
                                 count, not adaptive_coordination_number(),
                                 which locates the shell edge from the
                                 largest inter-neighbour gap and therefore
                                 returns 6 precisely when the extra oxygens
                                 lie close to the first six
structure_qc_schema_version      QC check-set version this row was tested
                                 under (see STRUCTURE_QC_SCHEMA_VERSION)
high_cn_qc_available             1 = the HIGH_CN test was applied to this
                                 row; 0 = it could not be re-tested (its
                                 structure folder was unavailable), so its
                                 structure_quality_flag reflects the older
                                 check set only
number_of_complete_BO6_octahedra complete BO6 units actually used for the
                                 bond-length, distortion and angle
                                 descriptors (<= number_of_B_atoms)
stacking_axis_used               a | b | c - the axis actually used
stacking_axis_ambiguous_flag     1 if the two longest lattice vectors
                                 differed by <2% in auto mode, else 0
dos_poscar_matches_opt_contcar_flag   (only with --check-dos-consistency)
                                 1 = dos/POSCAR agrees with the final
                                     optimization/CONTCAR
                                 0 = MISMATCH - inspect before trusting the
                                     row (e.g. the unrelaxed POSCAR was
                                     copied into dos/ by mistake)
                                 NaN = no CONTCAR available to compare with
max_dos_vs_opt_displacement_A    (only with --check-dos-consistency) largest
                                 site displacement between dos/POSCAR and
                                 optimization/CONTCAR
max_bo_distance_used             settings recorded for reproducibility
neighbour_search_radius_used
plane_tolerance_used
stacking_axis_mode
symmetrized_flag                 1 if --symmetrize was used, else 0
symprec_used

Incremental / resumable behaviour
----------------------------------
This script is safe to rerun after DEFAULT_BASE has changed - e.g. old
structure folders removed and new ones added, or DEFAULT_BASE only
containing a subset of everything ever calculated.

- --output and --sample-output are read first, if they already exist, and
  treated as the base truth. Every row already in --output is preserved,
  even if its structure folder is no longer present under --base.
- --base is searched for material folders; any material_id found there
  that is not already in --output is a NEW material and gets appended.
- A material_id already in --output is only recalculated when its stored
  structure_feature_status is not "OK", or its stored settings /
  structure_featurizer_version no longer match this run's settings/
  version, or --overwrite is passed explicitly.
- A structure folder going missing, or a recompute attempt failing, NEVER
  wipes a row that already holds a valid ("OK") result - the old values
  are kept and the material is reported as "PROTECTED" instead.
- --sample-output is rebuilt as the UNION of its previous contents and
  every material that currently has a dos/ folder under --base, so
  removing folders from --base never shrinks the sample file.
- --dry-run computes everything in memory (so the report is exact) but
  never writes, backs up, or otherwise touches --output/--sample-output.
- Each successful row records structure_featurizer_version plus the
  settings it was computed with, so a later change of --max-bo-distance,
  --stacking-axis, --symmetrize, etc. (or a bump of
  STRUCTURE_FEATURIZER_VERSION after a code change) automatically marks
  that row stale and triggers recomputation on the next run.
- Before any existing --output/--sample-output is overwritten, a
  timestamped backup copy is made, and the new file is written atomically
  (temp file + os.replace) so an interrupted run cannot corrupt it.

To reprocess everything from scratch regardless of stored status, pass
--overwrite. To fully restart from a clean Script 1 catalog, delete or
move away the existing --output/--sample-output first.
- Octahedron = six nearest O around each B (all periodic images kept;
  the same O atom may contribute two bonds through different images).
- Apical bonds = the two B-O vectors with the largest |projection|
  on the stacking axis; the other four are in-plane.
- B-O-B angles are computed from EXACTLY the same bonds selected into
  the BO6 octahedra (a single, unified first-neighbour definition for
  bond lengths and angles). The selected B-O bonds are grouped by the
  physical oxygen atom they attach to - each bond is translated by a
  lattice vector so that it anchors at the in-cell oxygen, which is
  exact under periodic boundary conditions - and every pair of O->B
  vectors at one oxygen defines one bridge angle. Bridges between a B
  atom and its own periodic image are included. B atoms with
  incomplete octahedra (LOW_CN) contribute neither bond-length nor
  angle statistics.
- B_site_coordination_number is averaged over ALL B atoms (it is a
  whole-structure descriptor), whereas bond-length, distortion and
  angle descriptors use only the complete BO6 octahedra.

Usage
-----
python features/02_add_structure_features.py --base /path/to/dft_calculations
python features/02_add_structure_features.py \
    --input 2_RP_perovskites_TM_MAG.csv \
    --output 3_RP_perovskites_TM_MAG.csv \
    --base /path/to/dft_calculations

# Preview what a run would do without touching any file on disk:
python features/02_add_structure_features.py --base /path/to/dft_calculations --dry-run

# Force every material to be recalculated from the current --base:
python features/02_add_structure_features.py --base /path/to/dft_calculations --overwrite
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import stat
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd
from pymatgen.core import Element, Structure
from pymatgen.io.vasp.outputs import Vasprun
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

# =============================================================================
# Defaults
# =============================================================================

DEFAULT_BASE = Path("dft_calculations")   # override with --base
DEFAULT_INPUT = Path("2_RP_perovskites_TM_MAG.csv")
DEFAULT_OUTPUT = Path("3_RP_perovskites_TM_MAG.csv")
DEFAULT_SAMPLE_OUTPUT = Path("4_sample.csv")

# Bump this whenever the descriptor-calculation logic changes in a way that
# would give different numbers for the same structure and settings. Rows
# stamped with an older version are treated as stale and recalculated on
# the next run (see row_is_up_to_date).
STRUCTURE_FEATURIZER_VERSION = "2.1.0"

# QC schema version. Bumped when a new quality CHECK is introduced, so a row
# can record which checks were actually applied to it. Adding a check does not
# retroactively test old rows - without this, a historical
# structure_quality_flag == "OK" would silently mean "OK under the old, weaker
# set of checks" while a fresh "OK" means "OK under the current set", and the
# two would be indistinguishable in the same column.
STRUCTURE_QC_SCHEMA_VERSION = "2.1.0"

# Per-row status/bookkeeping columns (not settings, not descriptors).
STATUS_COLUMNS = [
    "structure_file_used",
    "structure_feature_status",
    "structure_quality_flag",
    "structure_featurizer_version",
    "structure_qc_schema_version",
]

# Structure sources, in the order they are tried (see load_relaxed_structure).
STRUCTURE_SOURCES = [
    "dos/POSCAR",
    "dos/vasprun.xml",
    "optimization/CONTCAR",
    "optimization/vasprun.xml",
]

DESCRIPTOR_COLUMNS = [
    "mean_in_plane_lattice_length_A",
    "lattice_c_A",
    "c_over_mean_in_plane_lattice",
    "volume_per_formula_unit_A3",
    "density_g_cm3",
    "mean_in_plane_B_O_distance_A",
    "mean_apical_B_O_distance_A",
    "apical_to_in_plane_B_O_ratio",
    "std_B_O_distance_A",
    "octahedral_distortion_index",
    "mean_in_plane_B_O_B_angle_deg",
    "mean_out_of_plane_B_O_B_angle_deg",
    "effective_octahedral_tilt_deg",
    "B_site_coordination_number",
    "B_plane_interlayer_spacing_A",
]

METADATA_COLUMNS = [
    "number_of_B_atoms",
    "number_of_complete_BO6_octahedra",
    "number_of_high_coordination_B_atoms",
]

# Per-row provenance (NOT ML features - exclude from the feature matrix).
PROVENANCE_COLUMNS = [
    "stacking_axis_used",
    "stacking_axis_ambiguous_flag",
    # 1 = the HIGH_CN check was applied to this row; 0 = the row predates the
    # check and could not be re-tested (its structure folder was unavailable).
    # Numeric, so it belongs here rather than in the text-valued
    # STATUS_COLUMNS.
    "high_cn_qc_available",
]

# Only created when --check-dos-consistency is used (they would otherwise be
# all-NaN columns, when the optimization CONTCARs are not kept with the DOS runs).
CONSISTENCY_COLUMNS = [
    "dos_poscar_matches_opt_contcar_flag",
    "max_dos_vs_opt_displacement_A",
]

# Run settings recorded on every processed row for reproducibility
# (NOT ML features - exclude from the feature matrix). Also used, together
# with structure_featurizer_version, to decide whether a stored "OK" row is
# still up to date or needs to be recalculated (see row_is_up_to_date).
SETTINGS_COLUMNS = [
    "max_bo_distance_used",
    "neighbour_search_radius_used",
    "plane_tolerance_used",
    "stacking_axis_mode",
    "symmetrized_flag",
    "symprec_used",
    "check_dos_consistency_used",
]

# Text-valued metadata columns must be created with object dtype, otherwise
# pandas creates them as float64 and writing a string raises.
TEXT_METADATA_COLUMNS = {
    "stacking_axis_used",
    "stacking_axis_mode",
}

# =============================================================================
# General helpers
# =============================================================================


def site_symbols(site_label: object) -> list[str]:
    """Extract valid element symbols from a site label (Fe, Fe;Co, Fe/Co...)."""
    symbols: list[str] = []
    for symbol in re.findall(r"[A-Z][a-z]?", str(site_label)):
        try:
            Element(symbol)
        except Exception:
            continue
        if symbol not in symbols:
            symbols.append(symbol)
    return symbols


def material_id_from_folder(folder_name: str) -> Optional[str]:
    """mp-1002570_KMnO2 -> mp-1002570"""
    match = re.match(r"^(mp-\d+)(?:_.*)?$", folder_name.strip())
    return match.group(1) if match else None


def find_structure_directories(base_directory: Path) -> dict[str, Path]:
    """
    Map material_id -> material directory (the folder that contains dos/).

    The search is DEPTH-AGNOSTIC: any directory named mp-<digits> or
    mp-<digits>_<formula> is picked up wherever it sits below the base
    directory. This works for

        base/batch_001 Done/mp-123456_KMnO2/dos/POSCAR
        base/mp-123456_KMnO2/dos/POSCAR
        base/anything/else/mp-123456/dos/POSCAR

    without needing the intermediate folders to be named "batch*".

    Material folders that contain no dos/ and no optimization/ subfolder
    are ignored, so stray directories cannot shadow a real one.

    If two or more folders map to the SAME material_id, this is treated as
    a data-integrity error and the function stops the whole run with a
    clear message (sys.exit) rather than silently keeping one and
    discarding the rest - a silently discarded duplicate could hide a
    real, differently-calculated structure.
    """
    mapping: dict[str, Path] = {}
    duplicates: dict[str, list[Path]] = {}

    for candidate in sorted(base_directory.rglob("mp-*")):
        if not candidate.is_dir():
            continue

        material_id = material_id_from_folder(candidate.name)
        if material_id is None:
            continue

        has_calculation = (candidate / "dos").is_dir() or (
            candidate / "optimization"
        ).is_dir()
        if not has_calculation:
            continue

        if material_id in mapping:
            duplicates.setdefault(material_id, [mapping[material_id]]).append(
                candidate
            )
            continue

        mapping[material_id] = candidate

    if duplicates:
        print(
            "\nERROR: duplicate structure folders found under the DFT base "
            "directory - refusing to silently pick one per material_id:"
        )
        for material_id, paths in duplicates.items():
            print(f"  {material_id}:")
            for path in paths:
                print(f"    {path}")
        sys.exit(
            "ERROR: remove or rename the extra folder(s) listed above so "
            "each material_id maps to exactly one structure folder, then "
            "rerun."
        )

    return mapping


def load_relaxed_structure(structure_directory: Path) -> tuple[Structure, Path]:
    """
    Load the relaxed structure.

    Priority
    --------
    1. dos/POSCAR
    2. dos/vasprun.xml
    3. optimization/CONTCAR
    4. optimization/vasprun.xml

    dos/POSCAR is preferred because it is the geometry the SCF/DOS run
    actually executed on, so the structural descriptors (Script 2) and the
    DOS-derived electronic descriptors (Script 3) refer to the same input
    geometry - provided the DOS calculation is a static continuation of the
    optimization (NSW=0, IBRION=-1, POSCAR copied from the final CONTCAR).
    If the optimization CONTCARs are available, --check-dos-consistency
    verifies that condition per row via check_dos_poscar_consistency().

    dos/vasprun.xml is the second choice rather than optimization/CONTCAR:
    for a static run its final structure is the DOS geometry itself, so it
    preserves geometric/electronic consistency even when dos/POSCAR is
    absent.
    """
    candidate_files = [
        structure_directory / "dos" / "POSCAR",
        structure_directory / "dos" / "vasprun.xml",
        structure_directory / "optimization" / "CONTCAR",
        structure_directory / "optimization" / "vasprun.xml",
    ]
    errors: list[str] = []
    for structure_file in candidate_files:
        if not structure_file.exists() or structure_file.stat().st_size == 0:
            continue
        try:
            if structure_file.name in ("POSCAR", "CONTCAR"):
                return Structure.from_file(str(structure_file)), structure_file
            vasprun = Vasprun(
                str(structure_file),
                parse_dos=False,
                parse_eigen=False,
                parse_projected_eigen=False,
                parse_potcar_file=False,
            )
            return vasprun.final_structure, structure_file
        except Exception as exception:
            errors.append(f"{structure_file}: {exception}")
    details = "; ".join(errors) if errors else "no candidate structure file exists"
    raise FileNotFoundError(f"Could not load relaxed structure: {details}")


def check_dos_poscar_consistency(
    dos_structure: Structure,
    structure_directory: Path,
    lattice_tolerance: float = 1e-3,
    displacement_tolerance: float = 1e-2,
) -> tuple[float, float]:
    """
    Verify that dos/POSCAR really is the final optimized geometry, i.e. that
    the workflow was `cp optimization/CONTCAR dos/POSCAR` and not an
    accidental copy of the original unrelaxed POSCAR.

    Only called when --check-dos-consistency is passed. It requires the
    optimization CONTCARs to be present in the DFT tree; if they are not,
    it returns (nan, nan).

    Returns
    -------
    (match_flag, max_site_displacement_A)
        match_flag = 1.0   dos/POSCAR agrees with optimization/CONTCAR
                     0.0   MISMATCH - the DOS run did not use the optimized
                           geometry, or used a different cell
                     nan   no optimization/CONTCAR available to compare with

    A direct site-by-site comparison is attempted first (an exact file copy
    preserves atom order, so this is the expected path). If atom ordering
    differs, StructureMatcher is used as a periodic-aware fallback.
    """
    contcar_path = structure_directory / "optimization" / "CONTCAR"
    if not contcar_path.exists() or contcar_path.stat().st_size == 0:
        return np.nan, np.nan

    try:
        optimized_structure = Structure.from_file(str(contcar_path))
    except Exception:
        return np.nan, np.nan

    if dos_structure.composition != optimized_structure.composition:
        return 0.0, np.nan
    if len(dos_structure) != len(optimized_structure):
        return 0.0, np.nan

    lattice_difference = float(
        np.max(
            np.abs(
                np.asarray(dos_structure.lattice.matrix, dtype=float)
                - np.asarray(optimized_structure.lattice.matrix, dtype=float)
            )
        )
    )

    same_order = all(
        species_symbol(dos_site) == species_symbol(optimized_site)
        for dos_site, optimized_site in zip(dos_structure, optimized_structure)
    )

    if same_order:
        # Minimum-image site displacements in the DOS lattice.
        displacements: list[float] = []
        for dos_site, optimized_site in zip(
            dos_structure, optimized_structure
        ):
            fractional_difference = (
                np.asarray(dos_site.frac_coords, dtype=float)
                - np.asarray(optimized_site.frac_coords, dtype=float)
            )
            fractional_difference -= np.round(fractional_difference)
            displacements.append(
                float(
                    np.linalg.norm(
                        dos_structure.lattice.get_cartesian_coords(
                            fractional_difference
                        )
                    )
                )
            )
        max_displacement = float(max(displacements))

        if (
            lattice_difference <= lattice_tolerance
            and max_displacement <= displacement_tolerance
        ):
            return 1.0, max_displacement
        return 0.0, max_displacement

    # Atom order differs: fall back to a periodic-aware structural match.
    matcher = StructureMatcher(
        ltol=1e-3,
        stol=1e-2,
        angle_tol=0.1,
        primitive_cell=False,
        scale=False,
        attempt_supercell=False,
    )
    matched = bool(matcher.fit(dos_structure, optimized_structure))
    return (1.0 if matched else 0.0), np.nan


def species_symbol(site) -> str:
    """Element symbol of a site (majority species for disordered sites)."""
    try:
        return site.specie.symbol
    except Exception:
        majority = max(site.species.items(), key=lambda item: float(item[1]))[0]
        return majority.symbol


def angle_degrees(vector_1: np.ndarray, vector_2: np.ndarray) -> float:
    denominator = float(np.linalg.norm(vector_1) * np.linalg.norm(vector_2))
    if denominator <= 1e-14:
        return np.nan
    cosine = float(np.clip(np.dot(vector_1, vector_2) / denominator, -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


# =============================================================================
# Stacking-axis detection
# =============================================================================


def detect_stacking_axis(
    structure: Structure,
    stacking_axis: str = "auto",
) -> tuple[int, np.ndarray, float, float, int]:
    """
    Identify the RP stacking axis.

    stacking_axis
        "auto" : longest lattice vector (default)
        "a" | "b" | "c" : force lattice vector 0 | 1 | 2

    Returns
    -------
    (axis_index, unit_vector, lattice_c, lattice_a, ambiguous_flag)
        lattice_c      : length of the stacking-axis lattice vector
        lattice_a      : mean length of the two in-plane lattice vectors
        ambiguous_flag : 1 if the two longest lattice vectors differ by
                         less than 2% (auto mode only), else 0
    """
    lengths = np.asarray(structure.lattice.abc, dtype=float)
    ambiguous_flag = 0

    if stacking_axis in ("a", "b", "c"):
        axis_index = {"a": 0, "b": 1, "c": 2}[stacking_axis]
    elif stacking_axis == "auto":
        axis_index = int(np.argmax(lengths))
        sorted_lengths = np.sort(lengths)[::-1]
        if sorted_lengths[0] > 0 and (
            (sorted_lengths[0] - sorted_lengths[1]) / sorted_lengths[0] < 0.02
        ):
            ambiguous_flag = 1
            print(
                "  WARNING: primitive or body-centred cell suspected - the "
                "two longest lattice vectors are nearly equal "
                f"({sorted_lengths[0]:.3f} vs {sorted_lengths[1]:.3f} A). "
                "Automatic stacking-axis detection may be unreliable. "
                "Force the axis with --stacking-axis a|b|c or convert the "
                "structure to its conventional cell before running."
            )
    else:
        raise ValueError(f"Invalid stacking_axis: {stacking_axis!r}")

    axis_vector = np.asarray(structure.lattice.matrix[axis_index], dtype=float)
    unit_vector = axis_vector / np.linalg.norm(axis_vector)

    lattice_c = float(lengths[axis_index])
    in_plane = [lengths[i] for i in range(3) if i != axis_index]
    lattice_a = float(np.mean(in_plane))

    return axis_index, unit_vector, lattice_c, lattice_a, ambiguous_flag


# =============================================================================
# Atom selection and neighbour analysis
# =============================================================================


def get_b_and_oxygen_indices(
    structure: Structure,
    b_symbols: Iterable[str],
) -> tuple[list[int], list[int]]:
    b_symbol_set = set(b_symbols)
    b_indices: list[int] = []
    oxygen_indices: list[int] = []
    for index, site in enumerate(structure):
        symbol = species_symbol(site)
        if symbol in b_symbol_set:
            b_indices.append(index)
        if symbol == "O":
            oxygen_indices.append(index)
    if not b_indices:
        raise ValueError(
            f"No B atoms found for B-site symbols {sorted(b_symbol_set)}"
        )
    if not oxygen_indices:
        raise ValueError("No oxygen atoms found")
    return b_indices, oxygen_indices


def oxygen_neighbours_for_b(
    structure: Structure,
    b_index: int,
    oxygen_index_set: set[int],
    search_radius: float,
) -> list[dict[str, object]]:
    """
    All oxygen neighbours (INCLUDING distinct periodic images of the same
    oxygen atom) around one B atom, sorted by distance.

    NOTE: no deduplication by oxygen index. In small cells one oxygen atom
    legitimately supplies two B-O bonds through different periodic images.
    """
    b_site = structure[b_index]
    records: list[dict[str, object]] = []
    for neighbour in structure.get_neighbors(b_site, search_radius):
        oxygen_index = int(neighbour.index)
        if oxygen_index not in oxygen_index_set:
            continue
        records.append(
            {
                "oxygen_index": oxygen_index,
                "distance": float(neighbour.nn_distance),
                "vector_b_to_o": np.asarray(
                    neighbour.coords - b_site.coords, dtype=float
                ),
            }
        )
    return sorted(records, key=lambda record: float(record["distance"]))


def adaptive_coordination_number(
    sorted_distances: list[float],
    maximum_b_o_distance: float,
) -> int:
    """
    B-site oxygen coordination via the largest distance gap after the
    sixth neighbour; falls back to 6 when no clear gap exists.
    """
    usable = [d for d in sorted_distances if d <= maximum_b_o_distance]
    if len(usable) <= 6:
        return len(usable)
    upper_index = min(len(usable) - 1, 10)
    candidate_gaps = [
        (usable[i + 1] - usable[i], i + 1) for i in range(5, upper_index)
    ]
    if not candidate_gaps:
        return 6
    largest_gap, neighbour_count = max(candidate_gaps, key=lambda item: item[0])
    if largest_gap < 0.15:
        return 6
    return int(neighbour_count)


# =============================================================================
# Formula-unit and layer descriptors
# =============================================================================


def formula_units_in_cell(structure: Structure) -> float:
    _reduced, factor = (
        structure.composition.get_reduced_composition_and_factor()
    )
    factor = float(factor)
    if factor <= 0:
        raise ValueError("Invalid formula-unit factor")
    return factor


def cluster_periodic_planes(
    fractional_coordinates: list[float],
    tolerance: float,
) -> list[float]:
    """Cluster B atoms into planes along a fractional axis (periodic-safe)."""
    values = sorted(float(v % 1.0) for v in fractional_coordinates)
    if not values:
        return []
    cyclic_gaps = [
        (values[(i + 1) % len(values)] - values[i]) % 1.0
        for i in range(len(values))
    ]
    cut_index = int(np.argmax(cyclic_gaps))
    rotated = values[cut_index + 1 :] + [
        v + 1.0 for v in values[: cut_index + 1]
    ]
    clusters: list[list[float]] = [[rotated[0]]]
    for value in rotated[1:]:
        if value - clusters[-1][-1] <= tolerance:
            clusters[-1].append(value)
        else:
            clusters.append([value])
    return sorted(float(np.mean(cluster) % 1.0) for cluster in clusters)


def b_plane_interlayer_spacing(
    structure: Structure,
    b_indices: list[int],
    stacking_axis_index: int,
    lattice_c: float,
    plane_tolerance: float,
) -> float:
    """
    Largest periodic B-plane separation along the stacking axis.

    A reproducible RP interlayer/slab-separation proxy - NOT the true
    AO rock-salt block thickness.
    """
    fractional = [
        float(structure[i].frac_coords[stacking_axis_index]) for i in b_indices
    ]
    b_planes = cluster_periodic_planes(fractional, plane_tolerance)
    if not b_planes:
        return np.nan
    if len(b_planes) == 1:
        return lattice_c
    periodic_gaps = [
        (b_planes[(i + 1) % len(b_planes)] - b_planes[i]) % 1.0
        for i in range(len(b_planes))
    ]
    return float(max(periodic_gaps) * lattice_c)


# =============================================================================
# Main descriptor calculation
# =============================================================================


def compute_structure_descriptors(
    structure: Structure,
    b_symbols: list[str],
    maximum_b_o_distance: float,
    neighbour_search_radius: float,
    plane_tolerance: float,
    stacking_axis: str = "auto",
) -> tuple[dict[str, float], str, dict[str, object]]:
    """
    Calculate all 15 structural descriptors plus metadata counts.

    Returns
    -------
    (descriptor_dict, quality_flag, provenance_dict)
        provenance_dict holds stacking_axis_used and
        stacking_axis_ambiguous_flag.
        quality_flag is "OK" or a comma-joined subset of
        "LOW_CN", "HIGH_CN", "NO_BRIDGE" in that order - e.g.
        "LOW_CN,NO_BRIDGE" or "HIGH_CN". LOW_CN B atoms are EXCLUDED from
        octahedral statistics; HIGH_CN B atoms are INCLUDED via their
        nearest six oxygens and flagged for inspection.
        B atoms with incomplete octahedra are excluded from octahedral
        statistics; if no complete BO6 octahedron exists, a ValueError
        is raised (the row is then FAILED).
    """
    b_indices, oxygen_indices = get_b_and_oxygen_indices(structure, b_symbols)
    oxygen_index_set = set(oxygen_indices)

    (
        stacking_axis_index,
        c_unit_vector,
        lattice_c,
        lattice_a,
        ambiguous_flag,
    ) = detect_stacking_axis(structure, stacking_axis)

    in_plane_b_o_distances: list[float] = []
    apical_b_o_distances: list[float] = []
    all_b_o_distances: list[float] = []
    distortion_indices: list[float] = []
    coordination_numbers: list[int] = []
    incomplete_octahedra = 0
    high_coordination_sites = 0
    complete_octahedra = 0

    # Bridges: oxygen atom index -> O->B vectors of the SELECTED BO6
    # bonds attached to that oxygen (anchored at the in-cell oxygen).
    oxygen_bridges: dict[int, list[np.ndarray]] = {}

    # ---------------- B-centred octahedron analysis ----------------
    for b_index in b_indices:
        oxygen_neighbours = oxygen_neighbours_for_b(
            structure=structure,
            b_index=b_index,
            oxygen_index_set=oxygen_index_set,
            search_radius=neighbour_search_radius,
        )

        neighbour_distances = [
            float(record["distance"]) for record in oxygen_neighbours
        ]
        site_coordination_number = adaptive_coordination_number(
            neighbour_distances, maximum_b_o_distance
        )
        coordination_numbers.append(site_coordination_number)

        accepted_neighbours = [
            record
            for record in oxygen_neighbours
            if float(record["distance"]) <= maximum_b_o_distance
        ]
        octahedral_neighbours = accepted_neighbours[:6]

        # A site with MORE than six oxygens inside the accepted B-O shell is
        # not unambiguously BO6 under the selected cutoff: the [:6] slice above
        # discards the rest, so the tilt/distortion values describe an
        # idealised octahedron rather than the full local environment. This is
        # a QC WARNING requiring inspection, not a structural classification -
        # a weak seventh contact inside a deliberately generous --max-bo-distance
        # does not by itself establish formal seven-coordinate chemistry.
        # Without the flag the site is counted as a "complete BO6" with no
        # trace of the approximation.
        #
        # This is keyed on the ACCEPTED-NEIGHBOUR COUNT, not on
        # adaptive_coordination_number(). That function locates the shell edge
        # from the largest inter-neighbour gap, so it returns 6 precisely when
        # the extra oxygens lie CLOSE to the first six - i.e. it reports 6 for
        # the over-coordinated geometries this flag exists to catch. (It also
        # cannot return 7 at all when exactly seven oxygens are in range: the
        # gap loop then examines a single gap.) Using it here would leave the
        # flag almost never firing. No descriptor value is changed by this;
        # it is purely QC.
        if len(accepted_neighbours) > 6:
            high_coordination_sites += 1

        if len(octahedral_neighbours) < 6:
            # Incomplete octahedron: exclude this B atom from octahedral
            # statistics and record it via the LOW_CN quality flag.
            incomplete_octahedra += 1
            continue

        complete_octahedra += 1

        # Two bonds most aligned with the stacking axis are apical.
        projection_order = sorted(
            range(6),
            key=lambda position: abs(
                float(
                    np.dot(
                        np.asarray(
                            octahedral_neighbours[position]["vector_b_to_o"],
                            dtype=float,
                        ),
                        c_unit_vector,
                    )
                )
            ),
            reverse=True,
        )
        apical_positions = set(projection_order[:2])

        local_distances: list[float] = []
        for position, record in enumerate(octahedral_neighbours):
            distance = float(record["distance"])
            local_distances.append(distance)
            all_b_o_distances.append(distance)
            if position in apical_positions:
                apical_b_o_distances.append(distance)
            else:
                in_plane_b_o_distances.append(distance)

            # Register this selected bond at its oxygen atom for the
            # B-O-B bridge analysis (unified neighbour definition).
            oxygen_index = int(record["oxygen_index"])
            vector_o_to_b = -np.asarray(
                record["vector_b_to_o"], dtype=float
            )
            oxygen_bridges.setdefault(oxygen_index, []).append(
                vector_o_to_b
            )

        mean_local = float(np.mean(local_distances))
        distortion_indices.append(
            float(
                np.mean(
                    [((d - mean_local) / mean_local) ** 2 for d in local_distances]
                )
            )
        )

    if complete_octahedra == 0:
        raise ValueError(
            f"no complete BO6 octahedra: all {len(b_indices)} B atoms "
            f"have fewer than six oxygen neighbours within "
            f"{maximum_b_o_distance:.2f} A"
        )

    # ------- B-O-B bridge angles from the selected BO6 bonds only -------
    in_plane_b_o_b_angles: list[float] = []
    out_of_plane_b_o_b_angles: list[float] = []
    all_b_o_b_angles: list[float] = []

    for o_to_b_vectors in oxygen_bridges.values():
        if len(o_to_b_vectors) < 2:
            # Apical/rock-salt oxygens bond to a single B: no bridge.
            continue

        for first in range(len(o_to_b_vectors) - 1):
            for second in range(first + 1, len(o_to_b_vectors)):
                vector_1 = o_to_b_vectors[first]
                vector_2 = o_to_b_vectors[second]

                bond_angle = angle_degrees(vector_1, vector_2)
                if not np.isfinite(bond_angle) or bond_angle < 90.0:
                    # Discard accidental acute combinations
                    # (genuine corner-sharing bridges are 90-180 degrees).
                    continue

                # Exact B1->B2 vector through this shared oxygen.
                vector_b1_to_b2 = vector_2 - vector_1
                parallel = abs(float(np.dot(vector_b1_to_b2, c_unit_vector)))
                perpendicular = float(
                    np.linalg.norm(
                        vector_b1_to_b2
                        - np.dot(vector_b1_to_b2, c_unit_vector) * c_unit_vector
                    )
                )

                all_b_o_b_angles.append(bond_angle)
                if parallel > perpendicular:
                    out_of_plane_b_o_b_angles.append(bond_angle)
                else:
                    in_plane_b_o_b_angles.append(bond_angle)

    # ---------------- Final averages ----------------
    mean_in_plane_distance = float(np.mean(in_plane_b_o_distances))
    mean_apical_distance = float(np.mean(apical_b_o_distances))

    mean_all_angle = (
        float(np.mean(all_b_o_b_angles)) if all_b_o_b_angles else np.nan
    )
    mean_in_plane_angle = (
        float(np.mean(in_plane_b_o_b_angles))
        if in_plane_b_o_b_angles
        else np.nan
    )
    mean_out_of_plane_angle = (
        float(np.mean(out_of_plane_b_o_b_angles))
        if out_of_plane_b_o_b_angles
        else np.nan
    )
    tilt_angle = (
        (180.0 - mean_all_angle) / 2.0 if np.isfinite(mean_all_angle) else np.nan
    )

    descriptors = {
        "mean_in_plane_lattice_length_A": lattice_a,
        "lattice_c_A": lattice_c,
        "c_over_mean_in_plane_lattice": (
            lattice_c / lattice_a if lattice_a > 0 else np.nan
        ),
        "volume_per_formula_unit_A3": float(
            structure.volume / formula_units_in_cell(structure)
        ),
        "density_g_cm3": float(structure.density),
        "mean_in_plane_B_O_distance_A": mean_in_plane_distance,
        "mean_apical_B_O_distance_A": mean_apical_distance,
        "apical_to_in_plane_B_O_ratio": (
            mean_apical_distance / mean_in_plane_distance
            if mean_in_plane_distance > 0
            else np.nan
        ),
        "std_B_O_distance_A": float(np.std(all_b_o_distances, ddof=0)),
        "octahedral_distortion_index": float(np.mean(distortion_indices)),
        "mean_in_plane_B_O_B_angle_deg": mean_in_plane_angle,
        "mean_out_of_plane_B_O_B_angle_deg": mean_out_of_plane_angle,
        "effective_octahedral_tilt_deg": float(tilt_angle),
        "B_site_coordination_number": float(np.mean(coordination_numbers)),
        "B_plane_interlayer_spacing_A": b_plane_interlayer_spacing(
            structure=structure,
            b_indices=b_indices,
            stacking_axis_index=stacking_axis_index,
            lattice_c=lattice_c,
            plane_tolerance=plane_tolerance,
        ),
        "number_of_B_atoms": float(len(b_indices)),
        "number_of_complete_BO6_octahedra": float(complete_octahedra),
        "number_of_high_coordination_B_atoms": float(high_coordination_sites),
    }

    quality_flags: list[str] = []
    if incomplete_octahedra > 0:
        quality_flags.append("LOW_CN")
    if high_coordination_sites > 0:
        quality_flags.append("HIGH_CN")
    if not all_b_o_b_angles:
        quality_flags.append("NO_BRIDGE")
    quality_flag = ",".join(quality_flags) if quality_flags else "OK"

    provenance = {
        "stacking_axis_used": ["a", "b", "c"][stacking_axis_index],
        "stacking_axis_ambiguous_flag": int(ambiguous_flag),
    }

    return descriptors, quality_flag, provenance


# =============================================================================
# Optional symmetry refinement
# =============================================================================


def refine_structure(
    structure: Structure,
    symprec: float,
) -> Structure:
    """
    Refine a relaxed structure with SpacegroupAnalyzer to remove numerical
    noise (e.g. 179.6 degree pseudo-linear B-O-B bridges) before geometry
    extraction. Returns the refined conventional cell; falls back to the
    input structure with a warning if refinement fails.

    CAUTION: the optimizations used ISYM=0, so the relaxed geometry may
    legitimately break symmetry. Refinement can move atoms and erase those
    physical distortions, and the resulting structure is no longer the one
    the DOS calculation ran on. Use only as a sensitivity test on a
    separate dataset; never mix symmetrized and raw rows.
    """
    try:
        analyzer = SpacegroupAnalyzer(structure, symprec=symprec)
        refined = analyzer.get_refined_structure()
        print(
            f"  Symmetrized to {analyzer.get_space_group_symbol()} "
            f"(symprec={symprec})"
        )
        return refined
    except Exception as exception:
        print(
            f"  WARNING: symmetry refinement failed ({exception}); "
            "using the raw relaxed structure."
        )
        return structure


# =============================================================================
# Command-line interface
# =============================================================================


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Calculate RP structural descriptors from optimized SCAN "
            "geometries, incrementally and resumably"
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help=(
            "Script 1 catalog CSV (material_id, B_site, ...). Used to look "
            "up B_site for materials that are new to the output table. Not "
            "strictly required on every run if the existing --output "
            "already has B_site recorded for everything that needs it"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=(
            "Output CSV containing composition and structural descriptors. "
            "If it already exists it is read first and updated "
            "incrementally: previously processed rows are preserved even "
            "when their structure folder is no longer present under "
            "--base"
        ),
    )
    parser.add_argument(
        "--sample-output",
        type=Path,
        default=DEFAULT_SAMPLE_OUTPUT,
        help=(
            "Second output CSV containing the union of (a) every material "
            "already present in an existing --sample-output and (b) every "
            "material that currently has a dos/ folder under --base"
        ),
    )
    parser.add_argument(
        "--base",
        type=Path,
        default=DEFAULT_BASE,
        help="Base SCAN DFT directory containing batch* folders",
    )
    parser.add_argument(
        "--max-bo-distance",
        type=float,
        default=2.7,
        help=(
            "Maximum accepted B-O bonding distance, in A "
            "(2.7 A covers elongated Jahn-Teller Mn3+/Cu2+ and large-cell "
            "Fe2+/Co2+ bonds of up to ~2.66 A while excluding the next "
            "coordination shell)"
        ),
    )
    parser.add_argument(
        "--stacking-axis",
        choices=["auto", "a", "b", "c"],
        default="auto",
        help=(
            "RP stacking axis: 'auto' picks the longest lattice vector "
            "(default); 'a'/'b'/'c' force a specific lattice vector"
        ),
    )
    parser.add_argument(
        "--symmetrize",
        action="store_true",
        help=(
            "SENSITIVITY TEST ONLY - do not use for the production dataset. "
            "Refines each structure with SpacegroupAnalyzer before "
            "descriptor extraction. The optimizations were run with "
            "ISYM=0, so symmetry-breaking distortions in the relaxed "
            "geometry are physically meaningful; refining them away would "
            "also mean the structural descriptors no longer describe the "
            "geometry the DOS calculation used"
        ),
    )
    parser.add_argument(
        "--check-dos-consistency",
        action="store_true",
        help=(
            "OPT-IN. Compare dos/POSCAR against optimization/CONTCAR and "
            "record dos_poscar_matches_opt_contcar_flag and "
            "max_dos_vs_opt_displacement_A. It never rejects a row; it "
            "only records metadata"
        ),
    )
    parser.add_argument(
        "--symprec",
        type=float,
        default=0.01,
        help="Symmetry-detection tolerance used with --symmetrize",
    )
    parser.add_argument(
        "--neighbour-search-radius",
        type=float,
        default=4.0,
        help="Initial neighbour-search radius around each B atom, in A",
    )
    parser.add_argument(
        "--plane-tolerance",
        type=float,
        default=0.02,
        help=(
            "Fractional-axis tolerance for grouping B atoms into "
            "crystallographic planes"
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "Force a recompute attempt for EVERY material this run, even "
            "rows whose stored status is already OK with matching settings "
            "and featurizer version. A row that was already valid (OK) is "
            "never blanked just because the recompute attempt fails or its "
            "structure folder is now missing - the previous valid values "
            "are kept and the material is reported as PROTECTED instead"
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Compute everything in memory, so the report is exact, but "
            "never write, back up, or otherwise modify --output or "
            "--sample-output"
        ),
    )
    return parser.parse_args()


# =============================================================================
# Incremental-update helpers
# =============================================================================


def validate_material_id_column(dataframe: pd.DataFrame, table_label: str) -> None:
    """
    material_id must be present, nonblank and unique in every input and
    output table. Exits with a clear error otherwise (requirement: never
    silently proceed with ambiguous/duplicate/missing material_id data).
    """
    if "material_id" not in dataframe.columns:
        sys.exit(f"ERROR: {table_label} is missing a 'material_id' column")

    raw = dataframe["material_id"]
    blank_mask = raw.isna() | (raw.astype(str).str.strip() == "")
    if blank_mask.any():
        sys.exit(
            f"ERROR: {table_label} has {int(blank_mask.sum())} row(s) with "
            f"a blank or missing material_id"
        )

    stripped = raw.astype(str).str.strip()
    duplicated_mask = stripped.duplicated(keep=False)
    if duplicated_mask.any():
        counts = stripped[duplicated_mask].value_counts()
        details = ", ".join(f"{mid} (x{count})" for mid, count in counts.items())
        sys.exit(
            f"ERROR: {table_label} contains duplicate material_id values: "
            f"{details}"
        )


def load_existing_table(path: Path, table_label: str) -> Optional[pd.DataFrame]:
    """Read an existing CSV if present, validating material_id as we go."""
    if not path.exists():
        return None
    dataframe = pd.read_csv(path, dtype={"material_id": str})
    validate_material_id_column(dataframe, table_label)
    return dataframe


def backup_existing_file(path: Path) -> Optional[Path]:
    """
    Copy an existing file to a timestamped sibling before it is modified.
    Returns the backup path, or None if there was nothing to back up.
    """
    if not path.exists():
        return None
    timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    backup_path = path.with_name(f"{path.name}.bak.{timestamp}")
    shutil.copy2(path, backup_path)
    return backup_path


def atomic_write_csv(dataframe: pd.DataFrame, path: Path) -> None:
    """
    Write a CSV atomically via a temporary file + os.replace(), so an
    interrupted run can never leave a truncated or half-written output
    file. Preserves the target's existing permission bits, if any.
    """
    previous_mode = path.stat().st_mode if path.exists() else None

    descriptor, tmp_name = tempfile.mkstemp(
        dir=str(path.parent) or ".", prefix=f".{path.name}.", suffix=".tmp"
    )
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


def value_is_blank(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and np.isnan(value):
        return True
    if isinstance(value, str) and value.strip() == "":
        return True
    return False


def values_equal(stored: object, current: object) -> bool:
    """
    NaN/blank-aware, tolerant equality between a value already stored in a
    CSV cell and the corresponding current run-setting value. Used to
    decide whether a stored "OK" row's settings still match this run's.
    """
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


def row_is_up_to_date(
    row: pd.Series,
    run_settings: dict[str, object],
    featurizer_version: str,
    qc_schema_version: str,
) -> bool:
    """
    A row can be skipped iff ALL hold: status == "OK", the stored featurizer
    version matches, the stored QC schema version matches, the HIGH_CN check
    is confirmed to have been applied, and every stored setting matches the
    current command-line settings.

    The QC clauses matter because a row can carry status "OK" and the current
    featurizer version while its QC provenance is blank - a malformed row, a
    hand edit, or output from an intermediate development build. Skipping it
    would leave "OK" meaning "probably OK, unless one of the important cells
    happens to be empty", which is precisely the ambiguity the QC columns were
    added to remove.

    A row that legitimately cannot be re-tested (structure folder gone) keeps
    high_cn_qc_available = 0 and is therefore re-attempted on later runs. That
    is intentional: the attempt is cheap, it never destroys the preserved
    descriptors, and it means the row upgrades itself automatically the moment
    its folder reappears.
    """
    if str(row.get("structure_feature_status", "")) != "OK":
        return False
    if str(row.get("structure_featurizer_version", "")) != featurizer_version:
        return False
    if str(row.get("structure_qc_schema_version", "")) != qc_schema_version:
        return False
    if not values_equal(row.get("high_cn_qc_available", np.nan), 1):
        return False
    for column, current_value in run_settings.items():
        if not values_equal(row.get(column, np.nan), current_value):
            return False
    return True


def compute_row_result(
    b_site_value: object,
    structure_directory: Optional[Path],
    arguments: argparse.Namespace,
    run_settings: dict[str, object],
) -> dict:
    """
    Attempt to compute descriptors for one material. Pure function - it
    never touches any dataframe, so a caller can decide what to do with a
    failure (e.g. protect an existing valid row) before anything is
    mutated. Returns either
        {"success": True,  "values": {...}, "mismatched": bool}
    or
        {"success": False, "reason": str}
    """
    if structure_directory is None:
        return {
            "success": False,
            "reason": (
                "no mp-* folder for this material below the DFT base "
                "directory (calculation not run yet, removed, or not "
                "uploaded)"
            ),
        }

    try:
        b_symbols = site_symbols(b_site_value)
        if not b_symbols:
            if value_is_blank(b_site_value):
                raise ValueError(
                    "no B_site value available for this material (not "
                    "found in --input catalog or existing output)"
                )
            raise ValueError(f"Could not parse B_site value: {b_site_value!r}")

        relaxed_structure, structure_file = load_relaxed_structure(
            structure_directory
        )

        consistency_values: dict[str, float] = {}
        mismatched = False
        if (
            arguments.check_dos_consistency
            and structure_file.parent.name == "dos"
        ):
            match_flag, max_displacement = check_dos_poscar_consistency(
                relaxed_structure, structure_directory
            )
            consistency_values["dos_poscar_matches_opt_contcar_flag"] = match_flag
            consistency_values["max_dos_vs_opt_displacement_A"] = max_displacement
            mismatched = match_flag == 0.0

        working_structure = relaxed_structure
        if arguments.symmetrize:
            working_structure = refine_structure(
                relaxed_structure, arguments.symprec
            )

        descriptor_values, quality_flag, provenance = compute_structure_descriptors(
            structure=working_structure,
            b_symbols=b_symbols,
            maximum_b_o_distance=arguments.max_bo_distance,
            neighbour_search_radius=arguments.neighbour_search_radius,
            plane_tolerance=arguments.plane_tolerance,
            stacking_axis=arguments.stacking_axis,
        )

        values: dict[str, object] = {}
        values.update(descriptor_values)
        values.update(provenance)
        values.update(run_settings)
        values.update(consistency_values)
        values["structure_file_used"] = str(structure_file)
        values["structure_feature_status"] = "OK"
        values["structure_quality_flag"] = quality_flag
        values["structure_featurizer_version"] = STRUCTURE_FEATURIZER_VERSION
        values["structure_qc_schema_version"] = STRUCTURE_QC_SCHEMA_VERSION
        values["high_cn_qc_available"] = 1

        return {"success": True, "values": values, "mismatched": mismatched}

    except Exception as exception:
        return {"success": False, "reason": str(exception)}


def clear_row(
    dataframe: pd.DataFrame,
    dataframe_index,
    reset_columns: list[str],
) -> None:
    """
    Reset every descriptor/metadata/provenance/settings/status cell of one
    row. Only ever called on a row that is brand new or already
    FAILED/incomplete in main() - never on a row whose stored status is
    "OK" - so a valid previous result can never be wiped by this function.
    """
    for column in reset_columns:
        if column not in dataframe.columns:
            continue
        dataframe.at[dataframe_index, column] = (
            "" if column in TEXT_METADATA_COLUMNS else np.nan
        )
    for column in STATUS_COLUMNS:
        if column in dataframe.columns:
            dataframe.at[dataframe_index, column] = ""


def tables_equal(left: pd.DataFrame, right: pd.DataFrame) -> bool:
    """
    Content-based equality between two material_id-keyed tables, ignoring
    row order and dtype/formatting differences (e.g. 1 vs 1.0, NaN vs "").
    Used to decide whether an output file actually needs to be rewritten -
    a plain set-of-material_id comparison is NOT enough, since it misses
    the case where a material_id's DESCRIPTOR VALUES changed but its
    membership in the table did not.
    """
    if set(left.columns) != set(right.columns):
        return False
    if len(left) != len(right):
        return False

    columns = list(left.columns)
    left_sorted = left[columns].copy()
    right_sorted = right[columns].copy()
    left_sorted["material_id"] = left_sorted["material_id"].astype(str).str.strip()
    right_sorted["material_id"] = (
        right_sorted["material_id"].astype(str).str.strip()
    )
    left_sorted = left_sorted.sort_values("material_id").reset_index(drop=True)
    right_sorted = right_sorted.sort_values("material_id").reset_index(drop=True)

    if not (left_sorted["material_id"] == right_sorted["material_id"]).all():
        return False

    for column in columns:
        left_values = left_sorted[column]
        right_values = right_sorted[column]
        for left_value, right_value in zip(left_values, right_values):
            if not values_equal(left_value, right_value):
                return False
    return True


def restore_original_formatting(
    working_dataframe: pd.DataFrame,
    raw_snapshot: Optional[pd.DataFrame],
    unchanged_ids: set[str],
    managed_columns: list[str],
) -> pd.DataFrame:
    """
    Preserve the exact original text of an existing CSV wherever this
    script did not itself produce a new value, so a rerun cannot silently
    reformat data it never touched:

    - Columns this script does NOT compute (B_site, catalog columns,
      manual-review columns, columns added by Script 3, anything sample-
      only, ...) are copied verbatim from raw_snapshot for every
      material_id raw_snapshot has one for, regardless of whether that
      row's descriptors were recalculated this run. This is also how a
      column that exists only in --sample-output (e.g. a manual review
      column) gets carried into the final sample table even though the
      working dataframe never had it.
    - Columns this script DOES compute (descriptors/status/settings) are
      only restored from raw text for material_ids in `unchanged_ids`
      (rows that were not touched this run) - this stops pandas' dtype
      upcasting (e.g. an int column becoming float64 once a NaN is
      introduced elsewhere) from silently reformatting a row's stored
      values, e.g. "1" -> "1.0", even though this script did not actually
      change that row.

    raw_snapshot must be read as plain text (dtype=str, keep_default_na=
    False) so the values placed back are exactly what was on disk before.
    """
    if raw_snapshot is None:
        return working_dataframe

    result = working_dataframe.copy()
    result["material_id"] = result["material_id"].astype(str).str.strip()

    raw = raw_snapshot.copy()
    raw["material_id"] = raw["material_id"].astype(str).str.strip()
    raw_indexed = raw.set_index("material_id")
    raw_ids = set(raw_indexed.index)

    # Any column present in the old file but not yet in the working table
    # (e.g. a sample-only manual-review column) needs to exist before we
    # can populate it.
    for column in raw_indexed.columns:
        if column not in result.columns:
            result[column] = np.nan

    for column in raw_indexed.columns:
        if column == "material_id":
            continue

        target_ids = (
            unchanged_ids if column in managed_columns else raw_ids
        )
        if not target_ids:
            continue

        mask = result["material_id"].isin(target_ids) & result[
            "material_id"
        ].isin(raw_ids)
        if not mask.any():
            continue

        column_as_object = result[column].astype(object)
        mapped_values = result.loc[mask, "material_id"].map(raw_indexed[column])
        column_as_object.loc[mask] = mapped_values
        result[column] = column_as_object

    return result


# =============================================================================
# Main pipeline
# =============================================================================


def main() -> None:
    arguments = parse_arguments()

    if not arguments.base.exists():
        sys.exit(f"ERROR: DFT base directory not found: {arguments.base}")
    if arguments.neighbour_search_radius < arguments.max_bo_distance:
        sys.exit(
            "ERROR: --neighbour-search-radius must be greater than or "
            "equal to --max-bo-distance"
        )

    run_settings = {
        "max_bo_distance_used": arguments.max_bo_distance,
        "neighbour_search_radius_used": arguments.neighbour_search_radius,
        "plane_tolerance_used": arguments.plane_tolerance,
        "stacking_axis_mode": arguments.stacking_axis,
        "symmetrized_flag": int(arguments.symmetrize),
        "symprec_used": arguments.symprec if arguments.symmetrize else np.nan,
        "check_dos_consistency_used": int(arguments.check_dos_consistency),
    }

    possible_managed_columns = (
        DESCRIPTOR_COLUMNS
        + METADATA_COLUMNS
        + PROVENANCE_COLUMNS
        + SETTINGS_COLUMNS
        + CONSISTENCY_COLUMNS
    )
    # Columns this run actively populates (consistency columns only when
    # --check-dos-consistency is on, so a run without it never creates
    # all-NaN consistency columns - but if a PRIOR run already created
    # them, they stay in the dataframe and are preserved regardless).
    active_managed_columns = (
        DESCRIPTOR_COLUMNS + METADATA_COLUMNS + PROVENANCE_COLUMNS + SETTINGS_COLUMNS
    )
    if arguments.check_dos_consistency:
        active_managed_columns = active_managed_columns + CONSISTENCY_COLUMNS

    print(f"Searching DFT directory: {arguments.base}")
    # find_structure_directories() itself hard-exits with a clear error if
    # two folders map to the same material_id (never silently picks one).
    structure_directories = find_structure_directories(arguments.base)
    print(
        f"Found {len(structure_directories)} material folder(s) currently "
        f"on disk"
    )

    # ---- Load existing outputs, if present ----
    existing_output_df = load_existing_table(arguments.output, str(arguments.output))
    existing_sample_df = load_existing_table(
        arguments.sample_output, str(arguments.sample_output)
    )
    # Plain-text snapshots of the same files, used later to restore the
    # exact original formatting of any row/column this run does not
    # actually change (see restore_original_formatting).
    existing_output_raw = (
        pd.read_csv(arguments.output, dtype=str, keep_default_na=False)
        if arguments.output.exists()
        else None
    )
    existing_sample_raw = (
        pd.read_csv(arguments.sample_output, dtype=str, keep_default_na=False)
        if arguments.sample_output.exists()
        else None
    )

    existing_ids: set[str] = set()
    if existing_output_df is not None:
        existing_ids = set(
            existing_output_df["material_id"].astype(str).str.strip()
        )
        print(
            f"Existing output found: {arguments.output} "
            f"({len(existing_output_df)} row(s) will be preserved as the "
            f"starting point)"
        )
    else:
        print(f"No existing output at {arguments.output} - starting fresh")

    # ---- Load the Script-1 catalog, used for B_site lookups on brand-new
    #      materials (a structure needs its B-site species to be featurized)
    catalog_df: Optional[pd.DataFrame] = None
    if arguments.input.exists():
        catalog_df = pd.read_csv(arguments.input, dtype={"material_id": str})
        validate_material_id_column(catalog_df, str(arguments.input))
        missing_columns = [
            column
            for column in ("material_id", "B_site")
            if column not in catalog_df.columns
        ]
        if missing_columns:
            sys.exit(
                f"ERROR: {arguments.input} is missing required columns: "
                f"{missing_columns}"
            )
    elif existing_output_df is None:
        sys.exit(
            f"ERROR: neither the input catalog ({arguments.input}) nor an "
            f"existing output ({arguments.output}) exists - nothing to "
            f"process."
        )
    else:
        print(
            f"NOTE: {arguments.input} not found - new materials will only "
            f"be featurized if B_site is already recorded in the existing "
            f"output."
        )

    catalog_by_id: dict[str, pd.Series] = {}
    if catalog_df is not None:
        for _, catalog_row in catalog_df.iterrows():
            catalog_by_id[str(catalog_row["material_id"]).strip()] = catalog_row

    # ---- Build the working dataframe: the existing output is the base
    #      truth. Nothing is ever dropped from it here. ----
    if existing_output_df is not None:
        dataframe = existing_output_df.copy()
    elif catalog_df is not None:
        dataframe = pd.DataFrame(columns=list(catalog_df.columns))
    else:
        dataframe = pd.DataFrame(columns=["material_id", "B_site"])

    # Bring in any catalog-only columns so brand-new rows can carry them,
    # and so nothing from Script 1's output is lost.
    if catalog_df is not None:
        for column in catalog_df.columns:
            if column not in dataframe.columns:
                dataframe[column] = np.nan

    for column in active_managed_columns + STATUS_COLUMNS:
        if column not in dataframe.columns:
            dataframe[column] = (
                "" if column in TEXT_METADATA_COLUMNS or column in STATUS_COLUMNS
                else np.nan
            )
        elif column in TEXT_METADATA_COLUMNS:
            dataframe[column] = dataframe[column].astype(object)

    # ---- Discover brand-new material_ids: on disk, but not yet in output
    new_ids = sorted(set(structure_directories) - existing_ids)
    print(
        f"New material_id(s) found on disk (not yet in output): "
        f"{len(new_ids)}"
    )

    if new_ids:
        new_rows = []
        for material_id in new_ids:
            row_dict = {
                column: ("" if column in TEXT_METADATA_COLUMNS else np.nan)
                for column in dataframe.columns
            }
            row_dict["material_id"] = material_id
            if material_id in catalog_by_id:
                for column in catalog_df.columns:
                    row_dict[column] = catalog_by_id[material_id][column]
            for column in STATUS_COLUMNS:
                row_dict[column] = ""
            new_rows.append(row_dict)
        dataframe = pd.concat(
            [dataframe, pd.DataFrame(new_rows, columns=dataframe.columns)],
            ignore_index=True,
        )

    dataframe = dataframe.reset_index(drop=True)

    # Integrity check on the merged working table before we start mutating
    # individual rows (never silently proceed with duplicate material_id).
    validate_material_id_column(dataframe, "combined output table")

    id_to_index = {
        material_id: index
        for index, material_id in zip(
            dataframe.index, dataframe["material_id"].astype(str).str.strip()
        )
    }

    # ---- Decide which material_ids need (re)computation this run: new
    #      materials, plus existing ones that are stale or --overwrite ----
    recompute_ids = set(new_ids)
    for material_id in existing_ids:
        row = dataframe.loc[id_to_index[material_id]]
        if arguments.overwrite or not row_is_up_to_date(
            row, run_settings, STRUCTURE_FEATURIZER_VERSION,
            STRUCTURE_QC_SCHEMA_VERSION
        ):
            recompute_ids.add(material_id)

    print(f"Material(s) requiring (re)computation this run: {len(recompute_ids)}")

    successful_rows = 0
    successful_ids: set[str] = set()
    blanked_failed_ids: set[str] = set()
    failures: list[tuple[str, str]] = []
    protected_failures: list[tuple[str, str]] = []
    # Existing rows whose PREVIOUS status was already FAILED (not OK), and
    # whose only problem this run is that the structure folder is
    # unavailable. These keep their original scientific failure reason
    # (e.g. "no complete BO6 octahedra") instead of it being overwritten by
    # the generic "no mp-* folder" message - see the elif branch below.
    protected_historical_failures: list[tuple[str, str]] = []
    # Protected rows are not in touched_ids (their descriptors are deliberately
    # untouched), so restore_original_formatting() treats them as unchanged and
    # would copy the ORIGINAL text of high_cn_qc_available back over the 0 we
    # just wrote. Tracked here so the QC field alone can be reapplied after
    # restoration, without disturbing the byte-exact descriptor text.
    protected_qc_zero_ids: set[str] = set()
    mismatched_rows: list[str] = []

    ordered_recompute_ids = sorted(recompute_ids)
    total_to_process = len(ordered_recompute_ids)

    for row_number, material_id in enumerate(ordered_recompute_ids, start=1):
        dataframe_index = id_to_index[material_id]
        previous_status = str(
            dataframe.at[dataframe_index, "structure_feature_status"]
        )
        was_previously_ok = previous_status == "OK"

        structure_directory = structure_directories.get(material_id)

        b_site_value = (
            dataframe.at[dataframe_index, "B_site"]
            if "B_site" in dataframe.columns
            else None
        )
        if value_is_blank(b_site_value) and material_id in catalog_by_id:
            b_site_value = catalog_by_id[material_id].get("B_site")

        result = compute_row_result(
            b_site_value=b_site_value,
            structure_directory=structure_directory,
            arguments=arguments,
            run_settings=run_settings,
        )

        if result["success"]:
            for column, value in result["values"].items():
                if column not in dataframe.columns:
                    dataframe[column] = np.nan
                dataframe.at[dataframe_index, column] = value
            successful_ids.add(material_id)
            successful_rows += 1
            if result.get("mismatched"):
                mismatched_rows.append(material_id)
            print(f"[{row_number:4d}/{total_to_process}] OK {material_id}")
        else:
            if was_previously_ok:
                # Never overwrite a valid existing result with NaN/failure
                # just because a recompute (typically under --overwrite)
                # failed, or the structure folder is now missing.
                #
                # The descriptors are kept, but the QC provenance is recorded
                # honestly: this row could NOT be re-tested under the current
                # check set, so its structure_quality_flag reflects whatever
                # checks existed when it was computed. Leaving the column blank
                # would let a downstream filter read "not flagged" as "tested
                # and clean", which is exactly the grandfathering this column
                # exists to prevent.
                if "high_cn_qc_available" not in dataframe.columns:
                    dataframe["high_cn_qc_available"] = np.nan
                # A row already verified under the CURRENT check set keeps its
                # 1 - the check was genuinely applied, this run merely could
                # not repeat it. Anything else becomes an explicit 0.
                #
                # Both halves are required. A stored 1 alone is not proof: a
                # malformed, hand-edited or intermediate-build row can carry
                # high_cn_qc_available = 1 beside a blank or older
                # structure_qc_schema_version, i.e. "verified" under a check
                # set that did not include HIGH_CN. Trusting the 1 on its own
                # would let exactly that row pass the strict clean filter.
                previous_qc = dataframe.at[dataframe_index, "high_cn_qc_available"]
                previous_schema = str(
                    dataframe.at[dataframe_index, "structure_qc_schema_version"]
                    if "structure_qc_schema_version" in dataframe.columns
                    else ""
                ).strip()
                previous_qc_verified = (
                    values_equal(previous_qc, 1)
                    and previous_schema == STRUCTURE_QC_SCHEMA_VERSION
                )
                if not previous_qc_verified:
                    dataframe.at[dataframe_index, "high_cn_qc_available"] = 0
                    protected_qc_zero_ids.add(material_id)
                protected_failures.append((material_id, result["reason"]))
                print(
                    f"[{row_number:4d}/{total_to_process}] PROTECTED "
                    f"{material_id}: recompute failed ({result['reason']}); "
                    f"keeping previous OK values"
                )
            elif (
                material_id not in new_ids
                and structure_directory is None
            ):
                # Existing row whose stored status was already FAILED (or
                # otherwise not "OK"), and the only reason this run also
                # fails is that its structure folder is unavailable. Do NOT
                # call clear_row / overwrite structure_feature_status here -
                # that would replace a genuine scientific failure reason
                # (e.g. "no complete BO6 octahedra: all 4 B atoms have fewer
                # than six oxygen neighbours...") with the generic, less
                # informative "no mp-* folder ..." message, destroying
                # historical diagnostic evidence for no benefit: the row was
                # never going to have descriptors either way.
                #
                # This only fires for EXISTING rows (material_id in
                # existing_ids, i.e. not new_ids) whose folder is missing.
                # A brand-new material with no folder still falls through to
                # the else branch below and is recorded as FAILED normally.
                # An existing row whose folder IS present but a genuine
                # fresh computation failed also falls through to else, since
                # structure_directory is not None in that case.
                if "high_cn_qc_available" not in dataframe.columns:
                    dataframe["high_cn_qc_available"] = np.nan
                previous_qc = dataframe.at[dataframe_index, "high_cn_qc_available"]
                previous_schema = str(
                    dataframe.at[dataframe_index, "structure_qc_schema_version"]
                    if "structure_qc_schema_version" in dataframe.columns
                    else ""
                ).strip()
                previous_qc_verified = (
                    values_equal(previous_qc, 1)
                    and previous_schema == STRUCTURE_QC_SCHEMA_VERSION
                )
                if not previous_qc_verified:
                    dataframe.at[dataframe_index, "high_cn_qc_available"] = 0
                    protected_qc_zero_ids.add(material_id)
                protected_historical_failures.append((material_id, previous_status))
                print(
                    f"[{row_number:4d}/{total_to_process}] PROTECTED "
                    f"{material_id}: structure folder unavailable; keeping "
                    f"previous historical failure reason untouched "
                    f"({previous_status})"
                )
            else:
                clear_row(dataframe, dataframe_index, possible_managed_columns)
                dataframe.at[dataframe_index, "structure_feature_status"] = (
                    f"FAILED: {result['reason']}"
                )
                dataframe.at[dataframe_index, "structure_quality_flag"] = (
                    f"FAILED: {result['reason']}"
                )
                blanked_failed_ids.add(material_id)
                failures.append((material_id, result["reason"]))
                print(
                    f"[{row_number:4d}/{total_to_process}] FAILED "
                    f"{material_id}: {result['reason']}"
                )

    touched_ids = successful_ids | blanked_failed_ids
    recalculated_count = len(successful_ids & existing_ids)
    existing_failed_count = len(blanked_failed_ids & existing_ids)
    appended_count = len(new_ids)
    # A protected row whose QC provenance changed from blank to 0 WAS
    # modified, even though its descriptors were not.
    metadata_changed_ids = protected_qc_zero_ids
    preserved_count = len(existing_ids) - len(
        (touched_ids | metadata_changed_ids) & existing_ids
    )

    managed_columns_for_restore = possible_managed_columns + STATUS_COLUMNS

    # Restore the exact original formatting of anything this run did not
    # actually compute, so a rerun that changes nothing is byte-for-byte
    # identical to the file it started from (see restore_original_formatting).
    dataframe = restore_original_formatting(
        dataframe,
        existing_output_raw,
        unchanged_ids=existing_ids - touched_ids,
        managed_columns=managed_columns_for_restore,
    )

    # Reapply the one field restoration would have reverted. Doing it here,
    # rather than teaching restore_original_formatting() about individual
    # changed cells, keeps the descriptor text byte-exact while still letting
    # this deliberate QC change stick.
    if protected_qc_zero_ids:
        if "high_cn_qc_available" not in dataframe.columns:
            dataframe["high_cn_qc_available"] = np.nan
        qc_mask = (
            dataframe["material_id"].astype(str).str.strip()
            .isin(protected_qc_zero_ids)
        )
        dataframe.loc[qc_mask, "high_cn_qc_available"] = 0

    # ---- Build 4_sample.csv as the union of its previous contents and
    #      every material with a dos/ folder currently on disk. Never
    #      derive it only from what's currently on disk. ----
    existing_sample_ids: set[str] = set()
    if existing_sample_df is not None:
        existing_sample_ids = set(
            existing_sample_df["material_id"].astype(str).str.strip()
        )
    current_dos_ids = {
        material_id
        for material_id, directory in structure_directories.items()
        if (directory / "dos").is_dir()
    }
    sample_membership = existing_sample_ids | current_dos_ids

    output_ids = set(dataframe["material_id"].astype(str).str.strip())
    missing_from_output = sample_membership - output_ids
    if missing_from_output and existing_sample_df is not None:
        # Defensive: a material_id that was in the old sample but somehow
        # never made it into the old output. Pull it back in from the
        # sample table itself rather than silently dropping it.
        extra_rows = existing_sample_df[
            existing_sample_df["material_id"].astype(str).str.strip().isin(
                missing_from_output
            )
        ].copy()
        for column in extra_rows.columns:
            if column not in dataframe.columns:
                dataframe[column] = np.nan
        dataframe = pd.concat(
            [dataframe, extra_rows.reindex(columns=dataframe.columns)],
            ignore_index=True,
        )

    sample_dataframe = dataframe[
        dataframe["material_id"].astype(str).str.strip().isin(sample_membership)
    ].copy()

    # Bring back any column that exists only in the OLD sample file (e.g. a
    # manual-review column, or a column Script 3 added directly to
    # 4_sample.csv) - the working `dataframe` never had it, so without this
    # it would silently disappear from the rebuilt sample. Also restores
    # exact original formatting for sample rows this run did not touch.
    sample_dataframe = restore_original_formatting(
        sample_dataframe,
        existing_sample_raw,
        unchanged_ids=existing_sample_ids - touched_ids,
        managed_columns=managed_columns_for_restore,
    )

    if protected_qc_zero_ids:
        if "high_cn_qc_available" not in sample_dataframe.columns:
            sample_dataframe["high_cn_qc_available"] = np.nan
        sample_qc_mask = (
            sample_dataframe["material_id"].astype(str).str.strip()
            .isin(protected_qc_zero_ids)
        )
        sample_dataframe.loc[sample_qc_mask, "high_cn_qc_available"] = 0

    validate_material_id_column(dataframe, "final output table")
    validate_material_id_column(sample_dataframe, "final sample table")

    # Content-based comparison (not just a set-of-IDs comparison): a
    # material_id can stay a member of a table while its descriptor VALUES
    # change (e.g. it was recalculated), and that must still count as a
    # change requiring the file to be rewritten.
    output_would_change = existing_output_df is None or not tables_equal(
        dataframe, existing_output_df
    )
    sample_would_change = existing_sample_df is None or not tables_equal(
        sample_dataframe, existing_sample_df
    )

    # ---- Report ----
    print("\n" + "=" * 76)
    print(
        "SUMMARY"
        + (" (DRY RUN - nothing was written)" if arguments.dry_run else "")
    )
    print("=" * 76)
    print(f"Existing rows preserved unchanged          : {preserved_count}")
    print(f"Existing rows recalculated (succeeded)     : {recalculated_count}")
    print(f"Existing rows recalculated (failed)        : {existing_failed_count}")
    print(f"New material_id(s) appended                : {appended_count}")
    print(f"Rows failed this run (blanked, all)         : {len(failures)}")
    print(f"Rows protected (was OK, recompute failed)   : {len(protected_failures)}")
    print(f"Rows protected (was FAILED, folder missing) : {len(protected_historical_failures)}")
    print(f"Historical rows marked HIGH_CN untested     : {len(protected_qc_zero_ids)}")
    print(
        "Duplicate material_id(s) detected           : none "
        "(the script exits earlier otherwise)"
    )
    print(
        "Output file would be modified               : "
        f"{'yes' if output_would_change else 'no'} ({arguments.output})"
    )
    print(
        "Sample file would be modified               : "
        f"{'yes' if sample_would_change else 'no'} ({arguments.sample_output})"
    )
    print(f"Final output row count                      : {len(dataframe)}")
    print(f"Final sample row count                      : {len(sample_dataframe)}")

    if protected_failures:
        print(
            "\nWARNING: the following previously-OK material(s) failed to "
            "recompute this run and were left untouched:"
        )
        for material_id, reason in protected_failures:
            print(f"  {material_id}: {reason}")

    if protected_historical_failures:
        print(
            "\nINFO: the following previously-FAILED material(s) still have "
            "no structure folder this run; their original failure reason "
            "was left untouched:"
        )
        for material_id, previous_reason in protected_historical_failures:
            print(f"  {material_id}: {previous_reason}")

    if arguments.dry_run:
        print("\nDry run complete - no files were written.")
        return

    # ---- Backups + atomic writes (only touch a file that actually changed)
    if output_would_change:
        output_backup = backup_existing_file(arguments.output)
        if output_backup:
            print(f"\nBacked up existing output to: {output_backup}")
        atomic_write_csv(dataframe, arguments.output)
        print(f"Wrote output CSV: {arguments.output} ({len(dataframe)} rows)")
    else:
        print(f"\nOutput CSV unchanged - not rewritten: {arguments.output}")

    if sample_would_change:
        sample_backup = backup_existing_file(arguments.sample_output)
        if sample_backup:
            print(f"Backed up existing sample to: {sample_backup}")
        atomic_write_csv(sample_dataframe, arguments.sample_output)
        print(
            f"Wrote sample CSV: {arguments.sample_output} "
            f"({len(sample_dataframe)} rows)"
        )
    else:
        print(f"Sample CSV unchanged - not rewritten: {arguments.sample_output}")

    failure_log = arguments.output.with_name(arguments.output.stem + "_failed.txt")
    with failure_log.open("w", encoding="utf-8") as handle:
        for material_id, reason in failures:
            handle.write(f"{material_id}: FAILED: {reason}\n")
        for material_id, reason in protected_failures:
            handle.write(
                f"{material_id}: PROTECTED (kept previous OK values): "
                f"{reason}\n"
            )
        for material_id, previous_reason in protected_historical_failures:
            handle.write(
                f"{material_id}: PROTECTED (kept previous FAILED result, "
                f"folder unavailable): {previous_reason}\n"
            )
    print(f"Failure log: {failure_log}")

    if mismatched_rows:
        print(
            f"\nWARNING: {len(mismatched_rows)} material(s) whose dos/ "
            "geometry does not match optimization/CONTCAR:"
        )
        for material_id in mismatched_rows:
            print(f"  {material_id}")
        print(
            "  These rows have dos_poscar_matches_opt_contcar_flag = 0. "
            "Check that the DOS run is a static continuation of the "
            "relaxation before including them in the ML dataset."
        )

    print("\nQuality-flag summary:")
    flag_counts = dataframe["structure_quality_flag"].astype(str)
    flag_counts = flag_counts.str.split(":").str[0]  # collapse FAILED reasons
    for flag_value, count in flag_counts.value_counts().items():
        label = flag_value if flag_value.strip() else "(not processed)"
        print(f"  {label:<20} {count:>6}")

    print("\nNaN count by structural descriptor:")
    for column in DESCRIPTOR_COLUMNS:
        if column in dataframe.columns:
            missing_count = int(dataframe[column].isna().sum())
            print(f"  {column:<42} {missing_count:>6}")

    print("\nDone.")


if __name__ == "__main__":
    main()
