# RP perovskite screening with VASP and SCAN

Code for a high-throughput study of Ruddlesden–Popper (RP) perovskite oxides with a magnetic 3d
metal (Fe, Mn, Co, Ni or Cu) on the B site. It does two jobs:

1. **Calculations.** Finds candidates in the Materials Project and sets up and runs SCAN
   relaxations and density of states (DOS) calculations with VASP on an SGE cluster.
2. **Features.** Turns the composition, the relaxed structures and the DOS runs into one table
   of descriptors for machine learning.

Both parts are meant to be re-run. With hundreds of structures, jobs fail, queues time out and
folders get moved, so each script checks what is already done and only does what is missing.

## Contents

- [Workflow](#workflow)
- [Repository layout](#repository-layout)
- [Setup](#setup)
- [Part 1: calculations](#part-1-calculations)
- [Part 2: features](#part-2-features)
- [Choosing rows for machine learning](#choosing-rows-for-machine-learning)
- [Tests](#tests)
- [What is not in the repository](#what-is-not-in-the-repository)
- [Citing and licence](#citing-and-licence)

## Workflow

```
PART 1  calculations (VASP, SGE)
  Materials Project search ──► SCAN inputs ──► relaxation ──► DOS
          │                                         │           │
          ▼                                         ▼           ▼
PART 2  features (Python)                        dos/POSCAR  dos/vasprun.xml, OUTCAR
  01 composition ──► repair radii ──► 02 structure ──► 03 DOS descriptors ──► feature table
```

## Repository layout

```text
RP-Perovskite-VASP-Scan/
├── src/
│   ├── 01_search_magnetic_ABO_RP_spacegroup_candidates.py   # part 1, stage 1
│   └── 02_build_scan_vasp_inputs.py                         # part 1, stage 2
├── scripts/
│   ├── run_pipeline.sh          # runs part 1 and submits the SGE job arrays
│   ├── validate_stage2.py       # checks the calculation folders
│   ├── prepare_dos.py           # copies the relaxed CONTCAR to dos/POSCAR
│   └── submit_search.sh         # stage 1 as an SGE job on its own
├── features/
│   ├── 01_add_composition_features.py   # composition descriptors, no DFT needed
│   ├── repair_radius_features.py        # fixes B-site radii Shannon's table lacks
│   ├── 02_add_structure_features.py     # descriptors from the relaxed structures
│   ├── 03_extract_dos_descriptors.py    # electronic and magnetic descriptors
│   ├── run_structure_features.sh        # Slurm job for 02
│   └── run_dos_descriptors.sh           # Slurm job for 03
├── tools/
│   └── fetch_missing_kpoints.py # regenerates KPOINTS files that are missing
├── config/
│   ├── hpc_config.example.sh    # template for your cluster settings
│   └── README.md
├── tests/
│   ├── test_pipeline_helpers.py # validate_stage2.py and prepare_dos.py
│   └── test_search_outputs.py   # repository checks
├── environment.yml
├── CITATION.cff
├── LICENSE                      # MIT, for the code
└── LICENSE-DATA                 # terms for Materials Project data and VASP files
```

## Setup

You need Python 3.10, and for part 1 a cluster with SGE, VASP (I use 6.3.0), the VASP PAW PBE
pseudopotential library and a Materials Project API key.

```bash
git clone https://github.com/sofia4009/RP-Perovskite-VASP-Scan.git
cd RP-Perovskite-VASP-Scan
conda env create -f environment.yml
conda activate rp-perovskite-vasp-scan
```

`matminer` in the environment is only needed for `features/01_add_composition_features.py`.

---

## Part 1: calculations

### What it does

1. **Search** (`src/01_...`). For every A–B–O chemical system, queries the Materials Project and
   keeps entries whose space group is one that RP phases take (139, 14, 12, 62, 164, 127, 140, 87,
   63, 15). For each hit it writes a CIF (conventional cell), the `INCAR` and `KPOINTS` that
   pymatgen's `MPRelaxSet` gives for that structure, and a row in
   `magnetic_ABO_RP_spacegroup_candidates.csv` (formula, sites, space group, band gap, formation
   energy, energy above hull). An interrupted search carries on from the CSV and the files already
   written.
2. **SCAN inputs** (`src/02_...`). For each structure with Fe, Mn, Co, Ni or Cu, makes an
   `optimization/` and a `dos/` folder, rewrites the `INCAR` for SCAN (see
   [Calculation settings](#calculation-settings)) and builds the `POTCAR` from your
   pseudopotential library. Structures are grouped in batches of 15.
3. **Validation** (`scripts/validate_stage2.py`). Stops if any input file is missing or empty.
4. **Relaxation**, one SGE array task per structure. Tasks that already have a `CONTCAR` are
   skipped.
5. **DOS preparation** (`scripts/prepare_dos.py`). Copies `optimization/CONTCAR` to `dos/POSCAR`,
   and `CHGCAR` if there is one.
6. **DOS**, as a static run on the relaxed structure.

### Settings

Save your Materials Project API key in `~/.mp_api_key`, readable only by you:

```bash
echo "MP_API_KEY=your_key" > ~/.mp_api_key
chmod 600 ~/.mp_api_key
```

The pipeline also accepts a file holding only the key. To run the search on its own as a job,
use `qsub scripts/submit_search.sh` from the repository root.

Then copy the cluster settings and edit them:

```bash
cp config/hpc_config.example.sh config/hpc_config.sh
```

Set at least `PP_ROOT` (the folder holding `potpaw_PBE`), `VASP_COMMAND` (default
`gerun vasp_std`), and the wall time, parallel environment and core count for the relaxation and DOS
jobs. `config/README.md` lists every setting. `config/hpc_config.sh` is in `.gitignore`.

### Running

```bash
bash scripts/run_pipeline.sh
```

Progress goes to `work/pipeline.log`, and everything the pipeline makes goes under `work/`, which
is not in git.

- `SUBMIT_JOBS=false` builds and checks the inputs without submitting anything. It is a good first
  run on a new cluster.
- Existing stage 1 and 2 output is reused. Set `REBUILD_INPUTS=true` to rebuild it.
- After failed or timed-out tasks, run the script again; finished tasks are skipped.

### Calculation settings

`src/02_build_scan_vasp_inputs.py` starts from the `MPRelaxSet` `INCAR` and sets:

| | Relaxation | DOS |
|:--|:--|:--|
| Functional | `METAGGA = SCAN`, `LASPH = .TRUE.` | same |
| `ENCUT` | MPRelaxSet value or 600 eV, whichever is higher | same |
| Precision | `PREC = Accurate`, `LREAL = .FALSE.`, `ALGO = All` | same |
| Electronic | `EDIFF = 1E-5`, `NELM = 200` | same |
| Ionic | `IBRION = 2`, `ISIF = 3`, `NSW = 99`, `EDIFFG = -0.02`, `POTIM = 0.2` | `IBRION = -1`, `NSW = 0` |
| Symmetry | `ISYM = 0` | VASP default |
| Smearing | `ISMEAR = 0`, `SIGMA = 0.05` | `ISMEAR = -5` (tetrahedron) |
| Spin | `ISPIN = 2`, `MAGMOM` from MPRelaxSet | same |
| Mixing | `AMIX = 0.1`, `BMIX = 0.0001`, `AMIX_MAG = 0.4`, `BMIX_MAG = 0.0001` | same |
| DOS output | | `NEDOS = 2000`, `LORBIT = 11`, `ICHARG = 1` |
| Files written | `LCHARG`, `LWAVE = .TRUE.` | `LCHARG`, `LWAVE = .FALSE.` |

`KPOINTS` are the MPRelaxSet ones. The POTCAR variant for each element is set in `VARIANT` at the
top of the script (for example `Fe_sv`, `Mn_sv`, `Ni_pv`).

The starting `MAGMOM` is pymatgen's MPRelaxSet default, which is ferromagnetic. The calculations do
not search for the magnetic ground state.

### Missing KPOINTS

If stage 1 was interrupted or KPOINTS files were lost:

```bash
python tools/fetch_missing_kpoints.py \
  --csv work/stage1/magnetic_ABO_RP_spacegroup_candidates.csv \
  --kpoints-dir work/stage1/inputs/mprelax_kpoints \
  --dry-run
```

Leave out `--dry-run` to write the files. `--ids-file` limits it to a list of IDs.

---

## Part 2: features

Four scripts, run in this order. Each one reads the table the one before wrote and adds columns
to it, so every output still has the earlier columns.

| Step | Script | Reads | Writes |
|:--|:--|:--|:--|
| 1 | `01_add_composition_features.py` | `1_RP_perovskites_TM_MAG.csv` | `2_RP_perovskites_TM_MAG.csv` |
| 2 | `repair_radius_features.py` | `2_RP_perovskites_TM_MAG.csv` | the same file, updated |
| 3 | `02_add_structure_features.py` | `2_RP_...` + relaxed structures | `3_RP_...` and `4_sample.csv` |
| 4 | `03_extract_dos_descriptors.py` | `3_RP_...`, `4_sample.csv` + DOS runs | `4_RP_...` and `5_sample.csv` |

`1_RP_perovskites_TM_MAG.csv` needs the columns `material_id`, `formula`, `A_site`, `B_site` and
`Anion`, which the stage 1 CSV has. The `*_RP_*` tables hold every material; the `*_sample` tables
hold only the materials that have a DOS calculation.

Run `repair_radius_features.py` straight after step 1. Steps 3 and 4 keep the values they already
hold in rows they don't recompute, so a radius changed later in file 2 won't reach files 3 and 4.

### 1. Composition descriptors

```bash
python features/01_add_composition_features.py \
  --input 1_RP_perovskites_TM_MAG.csv --output 2_RP_perovskites_TM_MAG.csv
```

No DFT needed. Mixed sites such as `La;Sr` or `Fe;Co` are handled by weighting each element by
its fraction on that site, taken from the formula.

- **Site properties:** oxidation state, Shannon ionic radius (A site at CN 12, B site at CN 6),
  Pauling electronegativity, B-site d-electron count and valence electron count.
- **Geometric factors:** Goldschmidt tolerance factor and octahedral factor.
- **RP descriptors:** layer number *n*, B-site mixing entropy and mixing fraction.
- **Magpie:** 132 composition features from matminer.

Oxidation states come from pymatgen's guesser. When that fails (often for fractional formulas),
the B-site state is worked out from charge balance with O²⁻, and a fixed table is the last resort.
`Radius_CN_fallback_flag` and the `*_radius_CN_used` columns record when a radius came from a
coordination number other than the one asked for.

The script also adds empty columns (`encut`, `kpoints_density`, `smearing_width`, `hubbard_U_B`,
`vdw_correction`, `scf_iterations`) for calculation settings, unless the input already has them.

### 2. Repairing B-site radii

```bash
python features/repair_radius_features.py \
  --input 2_RP_perovskites_TM_MAG.csv --output 2_RP_perovskites_TM_MAG.csv --dry-run
```

Shannon's table has no radius for some oxidation states (Fe⁵⁺, Ni⁺, Co⁶⁺ and others), and for
fractional states step 1 could end up mixing an octahedral and a tetrahedral radius. This script
recomputes those B-site radii at CN 6, extrapolating along the element's CN-6 series where a value
is missing, and updates the tolerance and octahedral factors for those rows. An extrapolated radius
outside 0.2–1.8 Å is left empty.

It only writes its own seven columns, saves a `.bak` copy first, and logs every change in
`radius_repair_log.csv`. Three columns record where each radius came from:
`B_site_radius_operation`, `B_site_radius_cn_status` and `B_site_radius_ox_extrapolated_flag`
(1 = the value relies on extrapolation).

Some repaired rows (Fe⁵⁺ ferrates, for example) have no BO₆ octahedron at all, so their tolerance
and octahedral factors mean little. The flag column is there so they can be dropped.

Run it without `--dry-run` once the report looks right.

### 3. Structural descriptors

```bash
python features/02_add_structure_features.py \
  --input 2_RP_perovskites_TM_MAG.csv \
  --output 3_RP_perovskites_TM_MAG.csv \
  --sample-output 4_sample.csv \
  --base /path/to/dft_calculations \
  --dry-run
```

`--base` is the folder holding the calculations. Material folders named `mp-<id>` or
`mp-<id>_<formula>`, each with a `dos/` or `optimization/` subfolder, are found at any depth below
it. The structure is read from `dos/POSCAR` first, so the structural and electronic descriptors
come from the same geometry, then from `dos/vasprun.xml`, then from the `optimization/` files.

15 descriptors:

- **Cell:** mean in-plane lattice length, stacking-axis length, their ratio, volume per formula
  unit, density.
- **BO₆ octahedra:** mean in-plane and apical B–O distances, their ratio, spread of B–O distances,
  octahedral distortion index.
- **Connectivity:** mean in-plane and out-of-plane B–O–B angles, effective octahedral tilt, B-site
  coordination number, spacing between B-atom layers.

The stacking axis is taken as the longest lattice vector; `--stacking-axis a|b|c` sets it by hand
when two are nearly equal. The B–O bond cutoff is 2.7 Å (`--max-bo-distance`).

Each row gets a `structure_quality_flag`: `OK`, or `LOW_CN` (a B atom with fewer than six O
neighbours, left out of the octahedral averages), `HIGH_CN` (more than six inside the cutoff; the
nearest six are used), `NO_BRIDGE` (no B–O–B angle could be measured) or `FAILED`.

- `--symmetrize` is only for a sensitivity test. The relaxations used `ISYM = 0`, so distortions in
  the relaxed structures are real results.
- `--check-dos-consistency` compares `dos/POSCAR` with `optimization/CONTCAR`, if both exist, to
  catch a DOS run started from an unrelaxed structure.

### 4. DOS descriptors

```bash
python features/03_extract_dos_descriptors.py \
  --root /path/to/dft_calculations --pattern "**/dos" \
  --master 3_RP_perovskites_TM_MAG.csv --out 4_RP_perovskites_TM_MAG.csv \
  --master 4_sample.csv                --out 5_sample.csv \
  --dry-run
```

Each `--master` is paired with the `--out` after it. Keep that order, or the output of step 3 is
overwritten. Each DOS folder is read once and the results are added to every pair. The script reads
`vasprun.xml` (LORBIT = 11 projected DOS and eigenvalues), `OUTCAR` (moments on each atom) and, when
`vasprun.xml` can't be read, `PROCAR`.

- **Band gap:** total and per spin, VBM, CBM, metal / half-metal / direct-gap flags. Gaps below
  0.02 eV (`--metal-tol`) count as metallic.
- **B-site d band:** centre (occupied, full and empty states), width, filling in electrons per B atom
  and as a fraction.
- **DOS at E_F:** total (per atom), B d and O p, averaged over E_F ± 0.2 eV (`--ef-window`), plus
  spin polarisation.
- **O 2p and d–p:** O 2p band centre and width, d–O 2p charge-transfer energy, d–p PDOS overlap.
- **Orbital occupancies:** e_g and t_2g, in the global Cartesian frame.
- **Magnetism:** mean B-site moment (signed and absolute), largest moment, spread between B sites,
  total cell moment.

Things to keep in mind when using these columns:

- **O 2p band centre.** `O_2p_band_centre_vs_Ef` is averaged over the whole O p spectrum, occupied
  and empty states, the definition the project's earlier O 2p data used. That is not the occupied-only definition most
  catalysis papers use. `O_2p_band_centre_occ_vs_Ef` gives the occupied-only value.
- **Energy window.** The d-band width, filling fraction and overlap depend on `--d-window` (default
  E_F −10 to +5 eV). Keep it the same for the whole dataset.
- **e_g / t_2g.** These are only clean when the B–O bonds lie along the Cartesian axes. Rows with
  tilted octahedra have `octa_frame_ok = 0`.
- **Magnetic moment.** Use `B_mag_abs_mean`: the signed mean goes to zero for antiferromagnets.
  A moment of zero is a real value, not a missing one.
- **d–p overlap.** This measures how far the two spectra overlap in energy. It is not a measure of
  covalency or bonding strength.

### Re-running

Steps 3 and 4 are built to be run again and again:

- Rows already in the output are kept, even if their calculation folder has gone.
- Only new materials, failed or partial rows, and rows whose settings, script version or input files
  have changed are recomputed. `--overwrite` recomputes everything.
- A failed recompute never wipes a row that was already complete.
- Before a file is changed, a timestamped copy is saved, and the new file is written in one step,
  so an interrupted run can't leave a half-written CSV.
- `--dry-run` prints the full report and writes nothing. Use it first.

The job scripts `run_structure_features.sh` and `run_dos_descriptors.sh` are the Slurm jobs I use
for steps 3 and 4. Change the partition, account, environment and paths before using them.

## Choosing rows for machine learning

The tables keep every material, including failed and flagged ones, so that nothing disappears
without a trace. Choose the rows for a model with the QC columns, not by dropping empty cells:

```python
import pandas as pd

df = pd.read_csv("4_RP_perovskites_TM_MAG.csv", dtype={"material_id": str})
num = lambda c: pd.to_numeric(df[c], errors="coerce")

structure_ok = (df["structure_quality_flag"].eq("OK")
                & df["structure_qc_schema_version"].astype(str).eq("2.1.0")
                & num("high_cn_qc_available").eq(1))

dos_ok = (df["status"].eq("ok")
          & df["descriptor_source"].eq("VASPRUN_DOS")
          & df["dos_completeness"].eq("FULL")
          & num("descriptor_current_for_master").eq(1))

clean = df[structure_ok & dos_ok]
```

Columns that record settings, file paths, versions, status or provenance (for example
`max_bo_distance_used`, `structure_file_used`, `Radius_CN_fallback_flag`, `dos_dir`, `status`) are
for bookkeeping and should not be used as features. DOS-at-E_F features are close to zero for every
material with a gap, so they only make sense when `is_metal = 1`.

## Tests

```bash
pytest tests/
```

`test_pipeline_helpers.py` checks `validate_stage2.py` and `prepare_dos.py` on a dummy folder tree.
`test_search_outputs.py` checks that no material IDs are hard-coded in `src/`, `tools/`, `scripts/`
and `tests/`, and that `.gitignore` covers the secrets files. Neither checks the VASP settings or the
results.

## What is not in the repository

- **POTCAR files and VASP**, which are licensed and can't be shared. POTCARs are built on the cluster
  from `PP_ROOT`.
- **API keys and cluster settings** (`~/.mp_api_key`, `.env`, `config/hpc_config.sh`).
- **Calculation output and the feature tables.** `WAVECAR`, `CHGCAR`, `OUTCAR`, `vasprun.xml`,
  the `work/` folder and the CSV tables are large and stay on the cluster.

To reproduce a set of results, keep the stage 1 CSV (Materials Project IDs change between database
versions), the generated input folders, the VASP version, pseudopotential library and
`hpc_config.sh` used, and the settings each feature script records in its output.

## Citing and licence

The code is under the MIT licence. Data from the Materials Project keeps its own terms (see
`LICENSE-DATA`). If you use this workflow, please cite it, and also cite the Materials Project,
pymatgen, matminer and VASP.
