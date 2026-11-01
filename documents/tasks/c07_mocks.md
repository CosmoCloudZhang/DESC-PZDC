# c07_mocks: Diffsky and CosmoDC2 mock samples with the challenge's survey noise

## 1. Branch and worktree

- Branch `card/c07_mocks`, from the `development` commit that adds this card. The card was written against `development` at `9dcb087`; if `development` has moved since, read `git log 9dcb087..development` before starting. Record the actual base commit in the report.
- Worktree, created once by Claude (reuse it; never re-create, reset or remove it):

  ```bash
  git -C /pscratch/sd/y/yhzhang/DESC-PZDC/development worktree add /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c07_mocks -b card/c07_mocks development
  # every later command: cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c07_mocks && . ./ENV.sh && <command>
  ```
- Other cards run at the same time: `c06_som100` and possibly `c04_rehearsal`, each in its own worktree with its own Slurm jobs. Never touch their worktrees, branches, jobs or outputs; follow only your own job ids.

## 2. Goal

Two labelled mock catalogues, Diffsky (`roman_rubin_2023` v1.1.3) and CosmoDC2 (v1.1.4), each as one fixed noiseless sample and as noisy samples for the 1yr and 10yr depths. The noise is the challenge's own: RAIL's `ObsCondition` degrader, which is photErr's `LsstErrorModel` with the baseline v5.1 WFD survey-condition maps. It is identified from the error columns of the public test files and checked against them. These samples are the input of the R2 recipe (mock augmentation), which a later card adds to the runtime and compares with R0 and R1. Rubin bands only; no recipe, fit or comparison in this card.

## 3. Context

- **User's decisions, 31 October 2026** (quoted):
  > R2 augments the training sets with labelled mock galaxies. Use the latest versions of Diffsky and CosmoDC2 on NERSC; GalSBI is deferred. Redo the photometric noise following what the data challenge has been doing.
  > The noise should include the extended source errors.
- **AGENTS.md rules this card relies on** (quoted): "Survey maps come only from `/global/cfs/cdirs/lsst/groups/PZ/users/qhang/baseline_v5.1_maps/`, copied with checksums." "Noise is added once, to truth photometry. Never add noise to columns that already hold noisy photometry." "Non-detections and faint values are filled by the one shared function, the same way for references, targets and mocks." "Recipes and mocks are chosen only on the validation fold, by the pre-registered rule." RAILConda is locked, and there are no other environments.
- **The challenge's noise** (the challenge's `docs/index.rst`, "Photometric Smearing"): RAIL's wrapping of photErr, "extended and wrapped to account for realistic observing strategies", using "spatially varying depth maps" from the operations simulation. In RAIL this is `rail.creation.degraders.observing_condition_degrader.ObsCondition` (package `pz-rail-astro-tools`, which is **not** in RAILConda). Its documented interface, from the stub `rail/interactive/creation/degraders/observing_condition_degrader.pyi` in RAILConda:
  - it assigns each galaxy to a HEALPix pixel of `mask` (nside 128), with probabilities from `weight` (uniform when `weight=""`);
  - it builds an `LsstErrorModel` per pixel from `map_dict`, whose keys are `LsstErrorModel` arguments (`m5`, `nVisYr`, `airmass`, `gamma`, `msky`, `theta`, `km`, `tvis`, `EBV`, and scalars such as `nYrObs`), each a number or a map path (per band for `m5`, `nVisYr`, `gamma`, `msky`, `theta`, `km`);
  - `tot_nVis_flag=True` means that an `nVisYr` map holds the total number of visits in `nYrObs` years;
  - arguments that are not passed take `LsstErrorModel`'s defaults.
  The source (`pz-rail-astro-tools` 2.0.5, read in the first attempt's step 1 and kept in `cache/sources/c07/unpacked/`) adds the following.
  - `assign_pixels` takes each object's pixel from its own `ra` and `dec` (`healpy.ang2pix(nside, ra, dec, lonlat=True)`) when the catalogue has them. Only otherwise does it draw pixels at random by `weight`. Objects outside the mask get pixel −99 and photerr's default `LsstErrorModel`.
  - Per pixel, it calls `LsstErrorModel(**conditions)`. The conditions are the map values at that pixel plus every scalar in `map_dict` (`nYrObs`, and any other `LsstErrorModel` argument such as `sigLim`, `ndMode` or `extendedType`). `nVisYr` maps are divided by `nYrObs` when `tot_nVis_flag` is true, and `nYrObs` defaults to 10 when `nVisYr` is given without it.
  - When `EBV` is in `map_dict`, it adds `EBV × BAND_A_EBV[b]` (u 4.81, g 3.64, r 2.70, i 2.06, z 1.58, y 1.31) to the magnitudes before the error model.
  - RAIL's truth-to-observed pipeline (`rail/pipelines/degradation/truth_to_observed.py`) reddens the true magnitudes with a dust map before the error model, and dereddens the observed magnitudes after it.
  The organisers' project configuration is not public. Step 3 therefore tests a pre-registered list of candidates against the public test files' error columns.
- **Reference only:** the user's own noise in SOMZCloud (`DATASET/Y{1,10}/OBSERVE.py`) uses `LsstErrorModel(sigLim=1.0, absFlux=True, ndMode="sigLim", decorrelate=True, extendedType="auto", nYrObs=1 or 10)` with galaxy sizes and no maps. The public test files decide the depth set-up and the dust step (step 3). The extended-source errors follow SOMZCloud's recipe, because the test files carry no galaxy sizes:
  - `extendedType="auto"`, with `majorCol="major"` and `minorCol="minor"` in arcsec;
  - per component c (disk, bulge), `major_c = size_c × sqrt(magnification)` and `minor_c = major_c × (1 − e_c) / (1 + e_c)`;
  - with bulge fraction f, `major = f × major_bulge + (1 − f) × major_disk` and `minor = f × minor_bulge + (1 − f) × minor_disk`.
  The test files hold NaN for non-detections, so `ndMode` stays photerr's `"flag"` with NaN, not SOMZCloud's `"sigLim"`.
- **Earlier cards:** c01's `pipeline.paths`, `pipeline.records.write_record` and `git_describe`, `pipeline.data.scenarios` (`scenarios()`, `derive_seed(*keys)`), `pipeline.data.catalog` (`read_test`, `Scenario.public_path` and the snapshot manifest, as section 3 says; not `verify_snapshot`) and `pipeline.data.features` (the shared fill function; this card stores mocks like the public files, with NaN for non-detections, and never fills them); c02's `pipeline.submission.runtime` (`ZGRID`, upper end 3.0). c05's and c06's SOM and comparison code is not used.
- **Inputs (read-only):**
  - Diffsky: `/global/cfs/cdirs/lsst/shared/xgal/roman-rubin/roman_rubin_2023_v1.1.3/`, 99 HDF5 files `roman_rubin_2023_z_{0_1,1_2,2_3}_cutout_<n>.hdf5` (33 cutouts, each with all three redshift slabs; about 212 GB in total). This is the newest of `v1.1.1`–`v1.1.3` in that folder. Each file has a `metaData` group and one group per snapshot (names are digits), each with datasets including `ra`, `dec`, `redshift` (observed, with peculiar velocity), `redshiftHubble`, `galaxy_id`, `LSST_obs_{u,g,r,i,z,y}` (observed frame, with dust), and for the sizes `diskHalfLightRadiusArcsec`, `spheroidHalfLightRadiusArcsec`, `diskEllipticity`, `spheroidEllipticity`, `bulge_frac` and `magnification`.
  - CosmoDC2: `/global/cfs/cdirs/lsst/shared/xgal/cosmoDC2/cosmoDC2_v1.1.4_parquet/`, 131 files `cosmoDC2_v1.1.4_image_healpix<n>.parquet` (about 17 million rows and 308 columns each), including `ra`, `dec`, `redshift` (observed), `redshift_true`, `galaxy_id`, `mag_{u,g,r,i,z,y}_lsst` (lensed, with host extinction), and for the sizes `size_disk_true`, `size_bulge_true`, `ellipticity_disk_true`, `ellipticity_bulge_true`, `bulge_to_total_ratio_i` and `magnification`. The folders `cosmoDC2_v1.1.4_parquet_r1` and `_r2` are not used; step 1 reports how they differ (file names and schemas only).
  - Survey maps, under `/global/cfs/cdirs/lsst/groups/PZ/users/qhang/baseline_v5.1_maps/`:
    - `Y1/WFD/` and `Y10/WFD/`: `baseline_v5_1_0_10yrs_{ExgalM5,Median_seeingFwhmEff,Nvisits}_<b>-band-{1,10}-year-wfd_HEAL.fits` for b in ugrizy (36 files);
    - `EBV/ebv-nside-128-gcrs.fits`;
    - `masks/WFD-mask-nside-128.fits`.
    `Y4/`, `DDF/` and `masks/DDF-mask-nside-128.fits` are not used.
  - The public test files of the 16 scenarios: their positions and photometry only (`ra`, `dec`, `mag_{b}_lsst`, `mag_{b}_lsst_err`). Open each only with `catalog.read_test(s)` (path `s.public_path("test")`), after checking its sha256 (`records.sha256_file`) against its line `public/<s.file_name("test")>` in the snapshot manifest `paths.public() / load_config()["snapshot"]["checksums"]` (the `load_config` that `catalog.verify_snapshot` uses), whose own sha256 must equal `checksums_sha256` in `config/data.toml`. Never call `catalog.verify_snapshot` or `pipeline.data.folds --verify`: they hash the training and fold files, which this card never opens.
  - In RAILConda: photerr 1.6.0 (read its source to reproduce `LsstErrorModel` exactly) and healpy 1.20.1.
  - `ObsCondition`'s source: step 1 downloads the `pz-rail-astro-tools` wheel into the project cache, unpacks it there and only reads it (no install, no import from it, no execution).
- **Denylist** (never list, read or use): the organisers' data area `/global/cfs/cdirs/lsst/groups/PZ/data`, `nz_reserved.tgz` and any reserved or hidden truth, the full Cardinal and Flagship truth catalogues, v1's quarantined holdout products, and `admin_utils.evaluate_submission`, `run_submission` and `cleanup_submission_files`. In `qhang`'s folder, read only the files listed above.

## 4. Files

- **May create or change:** `config/mocks.toml`, `config/noise.toml`, `pipeline/mocks/__init__.py`, `pipeline/mocks/catalogs.py`, `pipeline/mocks/noise.py`, `tests/test_mocks_catalogs.py`, `tests/test_mocks_noise.py`, `scripts/mocks/sample.sh`, `scripts/mocks/noise.sh`.
- **Always allowed:** section 10 of this card.
- **Must not change:** everything else, and always `ENV.sh`, `AGENTS.md`, `pyproject.toml` and `config/entries.toml`. In particular `pipeline/data/`, `pipeline/selection/`, `pipeline/evaluation/` and `pipeline/submission/`.

## 5. Steps

Style: AGENTS.md section 5 and the docstring format of `pipeline/paths.py` (`Arguments`, `Returns`, `Raises`); blank lines inside suites keep their indentation; never run a formatter; runnable modules keep `def main(argv: list[str] | None = None) -> int` and the `__main__` guard. Commit after each step with a clear message (no metric or diagnostic values). Every command starts with `cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c07_mocks && . ./ENV.sh && `. The run id is `20261031-03` throughout.

1. **Start checks, sources and inventory** (login node, read-only except `work/` and `cache/`).
   - Read `AGENTS.md`, `CURRENT.md`, this card, `pipeline/paths.py`, `pipeline/records.py`, `pipeline/data/scenarios.py`, `pipeline/data/catalog.py`, `pipeline/data/features.py`, and photerr's source in RAILConda (`photerr/model.py`, `photerr/lsst.py` or wherever `LsstErrorModel` and its parameters are defined).
   - Run, in one command: `git merge-base --is-ancestor 6deb775 HEAD && test ! -e "$PZDC_OUTPUT/data/mocks/20261031-03" && test ! -e "$PZDC_OUTPUT/records/mocks/20261031-03" && echo READY`. Expected: `READY`. Then `ruff check pipeline tests && "$PYTHON" -s -P -m pytest`, and record the test count as the baseline.
   - `ObsCondition`'s source. If an earlier attempt already downloaded it (`work/c07_mocks/sources.json` exists and the wheel it names is in `cache/sources/c07/`), check that the wheel's sha256 equals the recorded one, reuse `cache/sources/c07/unpacked/` and do not download again; a different sha256 is a stop. Otherwise download and unpack it: `mkdir -p /pscratch/sd/y/yhzhang/DESC-PZDC/cache/sources/c07 && "$PYTHON" -s -P -m pip download --no-deps --only-binary :all: pz-rail-astro-tools -d /pscratch/sd/y/yhzhang/DESC-PZDC/cache/sources/c07 && "$PYTHON" -s -P -m zipfile -e /pscratch/sd/y/yhzhang/DESC-PZDC/cache/sources/c07/<the wheel> /pscratch/sd/y/yhzhang/DESC-PZDC/cache/sources/c07/unpacked`. Record the wheel's name, version and sha256 in `/pscratch/sd/y/yhzhang/DESC-PZDC/work/c07_mocks/sources.json`. Read `rail/creation/degraders/observing_condition_degrader.py`, and any module it imports from the same package, in full. If the download fails, record that and continue with steps 2–3 from the stub and photerr's source; the report must say so.
   - Inventory (rewritten when it exists from an earlier attempt) into `/pscratch/sd/y/yhzhang/DESC-PZDC/work/c07_mocks/inventory.json`, input metadata only: for the Diffsky and CosmoDC2 folders, the file names, sizes and the datasets or columns (names and dtypes) of the files step 2 uses, their row counts, and the `metaData` of one Diffsky file. Also the file-name and schema differences of `cosmoDC2_v1.1.4_parquet_r1` and `_r2` against `cosmoDC2_v1.1.4_parquet` (no data read from them). For the survey maps, only the sizes of the 38 listed files; never list `qhang`'s folders. Every dataset or column named in section 3 must exist in the files step 2 uses; otherwise stop.
2. **Noiseless samples** (`config/mocks.toml`, `pipeline/mocks/__init__.py`, `pipeline/mocks/catalogs.py`, `tests/test_mocks_catalogs.py`, `scripts/mocks/sample.sh`).
   - `config/mocks.toml` holds, per catalogue name (`diffsky`, `cosmodc2`): the folder, the files, the column names (`ra`, `dec`, `redshift`, `galaxy_id`, the six magnitude columns in the order u, g, r, i, z, y, and the six size columns of section 3 in the order disk size, bulge size, disk ellipticity, bulge ellipticity, bulge fraction, magnification), the cuts and the sample size. The files are fixed here, before any value is read: Diffsky, the three redshift slabs of the four smallest cutout numbers (9921, 9922, 9923, 9924; 12 files); CosmoDC2, the four files with the smallest HEALPix numbers in numeric order. Cuts: all six magnitudes finite, true i < 27.5, 0 < redshift <= 3.0, the six size columns finite, sizes >= 0, ellipticities in [0, 1), bulge fraction in [0, 1] and magnification > 0. Sample size: 1,000,000 rows per catalogue, drawn without replacement from all rows that pass the cuts, with `numpy.random.default_rng(scenarios.derive_seed("mocks", "sample", <name>))`, and kept in ascending order of the drawn row positions.
   - `catalogs.py` CLI:
     - `sample --run 20261031-03` refuses (exit 1, writing nothing) when `records.git_describe(paths.code())` ends in `-dirty`, or when `$PZDC_OUTPUT/data/mocks/<run>/` exists. Otherwise it writes, per catalogue, `$PZDC_OUTPUT/data/mocks/<run>/<name>_truth.hdf5`: flat HDF5 like the public files, with one dataset per column at the root: `object_id` (int64, 0 to N−1), `ra`, `dec`, `redshift`, `mag_true_{b}_lsst` (float64), `size_disk`, `size_bulge`, `ellipticity_disk`, `ellipticity_bulge`, `bulge_fraction`, `magnification` (float64, the input columns as read), `major` and `minor` (float64, arcsec, from section 3's recipe), `galaxy_id`, and `source_file` (int16, an index into the config's file list) and `source_row` (int64; for Diffsky the row within the concatenation of the file's snapshot groups in ascending numeric order of the group names). It also writes `sample.json` with the config, the seed, the counts per file before and after the cuts, and the sha256 of every input file.
     - `check --run 20261031-03` re-reads both truth files and checks the columns, dtypes, the row count 1,000,000, unique `object_id` 0 to N−1, the cuts, finiteness, and the sha256 values in `sample.json` for the outputs. It prints `sample check OK: 2 catalogues` or the failures, and never prints values.
   - Read only the columns you need (h5py dataset by dataset; `pyarrow.parquet.read_table(..., columns=...)` per file), one file at a time.
   - Tests on tiny synthetic Diffsky-like HDF5 and CosmoDC2-like parquet files in `tmp_path`: the cuts, the size recipe on hand-computed values, the seeded draw (identical twice, different for another name), the column layout, `source_file` and `source_row` pointing back to the right input rows, the dirty-tree and existing-folder refusals, and `check` failing on a corrupted output.
   - `scripts/mocks/sample.sh` from `scripts/template.sh` (keep its environment, thread exports and commit echo): `--qos=shared --cpus-per-task=8 --mem=14G --time=02:00:00 --job-name=pzdc_mocks_sample`; `"${PYTHON}" -s -P -m pipeline.mocks.catalogs sample --run 20261031-03`.
   - Run ruff, the full suite and `bash -n scripts/mocks/sample.sh`; commit; `git status --short --ignored && sbatch scripts/mocks/sample.sh`; follow it with `sacct -X -j <jobid> --format=JobID%24,State%24,ExitCode,Elapsed -n -P`; then `"$PYTHON" -s -P -m pipeline.mocks.catalogs check --run 20261031-03`.
3. **Noise maps and identification** (`config/noise.toml`, `pipeline/mocks/noise.py`, `tests/test_mocks_noise.py`; login node).
   - `config/noise.toml`: the map source folder, the 38 map files of section 3 by depth, band and quantity, nside 128, the bands, and the candidates below.
   - `noise.py maps --run 20261031-03` copies the 38 files into `$PZDC_OUTPUT/data/mocks/<run>/maps/` (keeping the file names), refusing when that folder exists, and writes `maps/manifest.json` with each source path and sha256, which must equal the copy's. Everything later reads the copies.
   - Reproduce `LsstErrorModel` exactly. From photerr's source, write a vectorised function that gives, for per-object arrays of the error-model parameters, the coadded 5σ depth per band, the observed magnitude for given random normals, and the reported error, with photerr's defaults for everything not passed (including `sigmaSys`, `gamma`, `highSNR`, `decorrelate`, `sigLim`, `ndMode` and `ndFlag`), for `extendedType="point"` and for `extendedType="auto"` with per-object `major` and `minor`. Record from photerr's source how `"auto"` scales the error, and whether that factor is at least 1 (equal for a point source). Test it against `photerr.LsstErrorModel` instantiated per pixel on synthetic magnitudes and sizes for 20 random parameter settings, with both extended types: equal coadded depths and equal reported errors given the same observed magnitudes (rtol 1e-10). If `ObsCondition`'s source shows that it does something photerr does not (extinction applied to magnitudes, a different pixel assignment, column renaming), reproduce that too, and say where in the source.
   - **Candidates** (pre-registered; predicted errors are for point sources, because the test files carry no sizes; N = 1 for 1yr and 10 for 10yr, with the maps of that depth; everything not named takes photerr's default):
     - **depth set-up A:** `m5` = `ExgalM5`, `nVisYr` = 1, `nYrObs` = 1 (the map is the coadded depth);
     - **B:** `m5` = `ExgalM5`, `nVisYr` = `Nvisits` with `tot_nVis_flag=True`, `nYrObs` = N;
     - **C:** `m5` = `ExgalM5`, `nYrObs` = N, `nVisYr` at photerr's default;
     - **D:** no `m5`; `theta` = `Median_seeingFwhmEff` and `nVisYr` = `Nvisits` with `tot_nVis_flag=True`, `nYrObs` = N.

     Each set-up comes in two variants, which gives the eight candidates A0, A1, B0, …, D1:
     - **0:** no dust; the error is evaluated at the stored magnitude;
     - **1:** the truth-to-observed dust step; the error is evaluated at the stored magnitude plus `EBV(pixel) × BAND_A_EBV[b]`, with the copied EBV map.
   - **Pixels.** Every test object's pixel is `healpy.ang2pix(128, ra, dec, lonlat=True)`, as `ObsCondition` does for a catalogue with positions. Objects outside the WFD mask are counted and left out.
   - **Identification** (`noise.py identify --run 20261031-03`). For each candidate, test file and band, take every finite (`mag`, `err`) pair, and compute the predicted error with the vectorised function at the object's pixel for that magnitude (plus the dust term for variant 1).
     - **Bins:** in each 0.25-mag bin of the stored magnitude, take the 1st percentile of `err / predicted` over the values whose predicted signal-to-noise ratio lies in [5, 100]. Bins with fewer than 200 values are left out. The lower envelope is used because extended-source errors are at least the point-source error, and the smallest galaxies are close to point sources; the median is reported too.
     - **Score:** for a candidate and a depth, the largest `|percentile − 1|` over bands and bins, pooling the test files of task sets 1–3 of that depth.
     - **Rule, fixed before any value is computed:** the candidate with the smallest maximum of its two depth scores is chosen when that maximum is at most 0.05. Task set 4 (blended) is scored and reported, not judged.
     - **sigLim:** the largest of {0, 1, 2, 3, 5} that does not exceed the smallest signal-to-noise ratio (`1 / (10**(err / 2.5) − 1)`) over all finite values of those 12 files, plus 1e-6.
     - **Report** in `$PZDC_OUTPUT/data/mocks/<run>/noise_identification.json`: every candidate's scores per depth, band and bin; for the chosen candidate, the share of values with `|err / predicted − 1| < 1e-4` per band and depth (a share near 1 means the organisers used point sources); `sigLim`; the NaN fraction per band and depth; the outside-mask counts; and the test objects' pixel lists per depth (for step 4).
     - **Exit:** 0 only when a candidate is chosen. If none is, do not stop at once: finish the report, commit, and stop before step 4 (that is the hand-back point).
   - Tests: synthetic catalogues with positions, degraded with `photerr.LsstErrorModel` per pixel under candidates A0, B0 and D1, make `identify`'s logic choose the candidate that made them: with point sources, at an exact-match share of 1 to 1e-4; with `"auto"` and synthetic sizes, from the lower envelope. Also test the dust term, the `maps` refusal and the manifest check.
   - Run ruff and the full suite; commit; then `"$PYTHON" -s -P -m pipeline.mocks.noise maps --run 20261031-03 && "$PYTHON" -s -P -m pipeline.mocks.noise identify --run 20261031-03`.
4. **Noisy samples** (`scripts/mocks/noise.sh`; Slurm).
   - `noise.py apply --run 20261031-03` refuses on a dirty tree, when `noise_identification.json` chose no candidate, or when any output exists. For each catalogue and depth:
     - **Pixels:** every mock object gets the pixel of a test object drawn uniformly, with replacement, from the in-mask objects of the eight test files of that depth, with `numpy.random.default_rng(scenarios.derive_seed("mocks", "pixels", <name>, <depth>))`. The mocks then follow the depth distribution of the challenge's test sample instead of their own sky positions. This is a deliberate difference from `ObsCondition`; the report says so.
     - **Noise:** drawn per pixel with the chosen candidate, `extendedType="auto"` with the truth file's `major` and `minor`, and the identified `sigLim` (`ndMode="flag"`, NaN), with `numpy.random.default_rng(scenarios.derive_seed("mocks", "noise", <name>, <depth>))`. For variant 1, the true magnitudes are reddened by `EBV(pixel) × BAND_A_EBV[b]` before the noise, and the observed magnitudes dereddened by the same amount after it; the errors are not changed.
     - **Output:** `$PZDC_OUTPUT/data/mocks/<run>/<name>_<depth>.hdf5` with `object_id`, `redshift`, `pixel`, `mag_{b}_lsst` and `mag_{b}_lsst_err` (float64, NaN for non-detections, like the public files). The true magnitudes stay in `<name>_truth.hdf5`. Noise is added once, to the true magnitudes.
     - **Record:** `records.write_record("mocks", "20261031-03", ...)` with the config files, the seeds, the sha256 of every input (the source files, the map copies, the public test files read in step 3) and every output, and `extra` naming the chosen candidate, `extendedType="auto"` and `sigLim`.
   - `noise.py check --run 20261031-03` checks:
     - the four noisy files exist, with the expected columns and dtypes and 1,000,000 rows each, and their `object_id` equals the truth file's;
     - the closure test: for each noisy file, the chosen candidate's predicted errors (with `"auto"` and the object's `major` and `minor`) at each object's own `pixel` match the stored errors (`|err / predicted − 1| < 1e-4`) for at least 0.999 of its finite values;
     - the sha256 values in the record, and that the record is present and clean.

     It prints `noise check OK: 4 samples` or the failures, and never prints values. It also writes `noise_check.json`: per depth and band, the median error of the noisy mocks and of the public test files of task sets 2–3 in 0.25-mag bins of the observed magnitude, and their ratio. This is a diagnostic, reported and not judged.
   - `scripts/mocks/noise.sh`: `--qos=shared --cpus-per-task=8 --mem=14G --time=02:00:00 --job-name=pzdc_mocks_noise`; `"${PYTHON}" -s -P -m pipeline.mocks.noise apply --run 20261031-03`.
   - Run ruff, the full suite and `bash -n scripts/mocks/noise.sh`; commit; `git status --short --ignored && sbatch scripts/mocks/noise.sh`; follow it; then `"$PYTHON" -s -P -m pipeline.mocks.noise check --run 20261031-03`.
5. **Report.** Fill in section 10 after every job has finished, run the acceptance commands once more, and commit.

### Amendment of 1 November 2026: GAaP noise under run `20261101-01`

- **User's decision, 1 November 2026** (quoted): "Yes, use GAaP". The extended-source errors are photErr's `extendedType="gaap"`, which RAIL's truth-to-observed pipeline uses for its LSST error model (`rail/pipelines/degradation/apply_phot_errors.py`: `extendedType="gaap"`, `majorCol="major"`, `minorCol="minor"`). They are no longer `"auto"`.
- **Why.** Step 3's identification under run `20261031-03` (reported in section 10) rejected all eight candidates. Claude then reviewed that report and the public test files' error columns. The stored errors sit at photErr's GAaP factor at the maximum aperture (`aMax` = 2.0″), when:
  - the PSF comes from the seeing map at the object's pixel;
  - the map depth `ExgalM5` is the coadded depth;
  - airmass is 1.

  On that model, the median of stored over predicted error is within about 1 % of 1 in r and i at both depths, with a spread of a few per cent. That spread could mean that the organisers drew pixels at random instead of from positions. Step 3b tests this family and, if pixels were random, finds each object's pixel.
- **What stays.** Steps 1–3 and run `20261031-03` are done and are never written again. Its truth files, `sample.json`, `maps/` and `noise_identification.json` are now read-only inputs. Steps 3b and 4b below replace step 4. Everything in sections 3–9 holds unless this amendment says otherwise.
- **Files (additions to section 4):**
  - `scripts/mocks/identify.sh` (new);
  - `config/noise.toml` gains a table for run `20261101-01`, and its existing content keeps describing run `20261031-03`;
  - `pipeline/mocks/noise.py` and `tests/test_mocks_noise.py` change, but the code path of run `20261031-03` keeps working as it is.

3b. **GAaP identification** (`noise.py identify --run 20261101-01`, through Slurm with `scripts/mocks/identify.sh`).
   - **Inputs:**
     - the maps in `$PZDC_OUTPUT/data/mocks/20261031-03/maps/`, each checked first against its `manifest.json`;
     - the public test files, as section 3 says (sha256 against the snapshot manifest, then `catalog.read_test`).
   - **Candidates** (pre-registered; `extendedType="gaap"` with photErr's default `aMin` and `aMax`; `theta` = the `Median_seeingFwhmEff` map of that depth in every candidate; everything not named takes photErr's default). Each candidate is one choice from each of three options, which gives eight candidates named `GA10`, `GA11`, `GAd0`, `GAd1`, `GD10`, `GD11`, `GDd0`, `GDd1` (depth, airmass, dust):
     - depth set-up: A or D, as in step 3;
     - airmass: 1.0 (`1`) or photErr's default (`d`);
     - dust: variant 0 or 1, as in step 3.
   - **Ratio.** A value is usable when its stored signal-to-noise ratio, `1 / (10**(err / 2.5) − 1)`, lies in [5, 100]. For a usable finite (`mag`, `err`) value at pixel p:
     - `nsr_stored = sqrt(max((10**(err / 2.5) − 1)**2 − sigmaSys**2, 0))`;
     - `nsr_point` is the candidate's random noise-to-signal ratio for a point source at p, with `sigmaSys = 0`, at the stored magnitude plus the dust term for variant 1;
     - `cap = (aMax / FWHM_TO_SIGMA) / psf_sig(p)`, photErr's GAaP factor `sqrt(A_ap / A_psf)` with both aperture axes at `aMax`, where `psf_sig` is photErr's PSF width (`_get_psf_sig`, `theta × airmass**0.6 / FWHM_TO_SIGMA`);
     - `s = nsr_stored / (nsr_point × cap)`.

     With the right candidate and pixel, `s ≤ 1` up to rounding, and `s = 1` for every galaxy whose GAaP aperture reaches `aMax`.
   - **Stage 1, pixels from positions** (`healpy.ang2pix(128, ra, dec, lonlat=True)`). A file is judged when it is one of the task-set 1–3 test files and has at least 100 usable values.
     - **Exact share:** for each candidate and judged file, the share of usable values with `|s − 1| < 1e-4`.
     - **Rule:** a candidate passes when its exact share is at least 0.3 in every judged file. Among the passing candidates, the one with the largest mean exact share is chosen, with pixels from positions.
   - **Stage 2, random pixels** (only if no candidate passes stage 1).
     - **Candidate:** the one whose largest `|median(s) − 1|` over bands r, i and z and both depths, pooling task sets 1–3 per depth, is smallest.
     - **Search:** every object of task sets 1–3 with at least four usable bands is searched over every WFD mask pixel. It matches a pixel when `|s_b − 1| < 1e-4` in at least four of its usable bands.
     - **Rule:** a file's match share is the share of such objects that match exactly one pixel. The candidate is chosen, with random pixels, when its match share is at least 0.3 in every judged file.
     - **Saved:** the matched pixel of every matched object, per depth (`matched_pixels`), and the distribution of matched pixels against a uniform draw over the mask.
   - **Stage 3, statistical** (only if stages 1 and 2 both fail). The stage-2 candidate is chosen, as a statistical match, when its largest `|median(s) − 1|` over r, i and z and both depths is at most 0.03. Its pixels are assigned as in step 4 (drawn from the test objects' pixels).
   - **If no stage chooses a candidate:** write the report, commit, and stop before step 4b.
   - **Running it.** The search is vectorised and chunked (for example, prefilter the pixels on one band, then check the others). It runs in the Slurm job, never on the login node.
   - **Output:** `$PZDC_OUTPUT/data/mocks/20261101-01/noise_identification.json`, holding:
     - every candidate's stage-1 exact shares and medians of `s`, per file and band;
     - the stage reached, the chosen candidate and how its pixels are assigned;
     - `sigLim`, identified as in step 3;
     - the pixel pools for step 4b.

     `identify` refuses when the run folder exists, and exits 0 only when a candidate is chosen.
   - **Launcher:** `scripts/mocks/identify.sh` from `scripts/template.sh`, with `--qos=shared --cpus-per-task=8 --mem=14G --time=02:00:00 --job-name=pzdc_mocks_identify`; it runs `"${PYTHON}" -s -P -m pipeline.mocks.noise identify --run 20261101-01`.
   - **Tests** on synthetic catalogues with synthetic sizes, degraded per pixel with `photerr.LsstErrorModel(extendedType="gaap", ...)`:
     - with pixels from positions, the right candidate is chosen at stage 1;
     - with random pixels, stage 1 fails, and stage 2 chooses the right candidate with the right matched pixels;
     - `s ≤ 1`, with the pile-up at 1 for galaxies at the cap;
     - the stage-3 rule works on a synthetic case.
   - **Then:** run ruff, the full suite and `bash -n scripts/mocks/identify.sh`; commit; `git status --short --ignored && sbatch scripts/mocks/identify.sh`; follow the job with `sacct`; read only its exit state and the stage and candidate it chose.

4b. **Noisy samples under run `20261101-01`**: step 4 as written, with these differences.
   - **Inputs:** the truth files `$PZDC_OUTPUT/data/mocks/20261031-03/<name>_truth.hdf5`, checked against `sample.json`'s sha256, and the maps in `20261031-03/maps/`, checked against the manifest.
   - **Noise:** the chosen G-candidate, with `extendedType="gaap"`, the truth file's `major` and `minor`, `theta` = the seeing map at the pixel, airmass and dust as the candidate says, `sigLim` as identified, and NaN non-detections.
   - **Pixels:** after stage 1 or 3, as in step 4 (drawn from the test objects' pixels of that depth). After stage 2, drawn uniformly with replacement from that depth's `matched_pixels`, with the same seed derivation.
   - **Outputs** go into `$PZDC_OUTPUT/data/mocks/20261101-01/`. The record is `records.write_record("mocks", "20261101-01", ...)`. Its inputs include the `20261031-03` truth files and maps, and its `extra` names the chosen candidate, the stage, `extendedType="gaap"` and `sigLim`.
   - **Check:** `noise.py check --run 20261101-01`, as in step 4. The closure test uses GAaP with each object's `major` and `minor` at its own pixel.
   - **Launcher:** `scripts/mocks/noise.sh` runs `"${PYTHON}" -s -P -m pipeline.mocks.noise apply --run 20261101-01`.

- **Acceptance.** These replace section 6's `identify` and `noise check` lines; the other lines of section 6 stand.
  - `"$PYTHON" -s -P -m pipeline.mocks.noise identify --run 20261101-01` ran once in step 3b, through Slurm, and exited 0. Report its exit code and the stage it reached.
  - `"$PYTHON" -s -P -m pipeline.mocks.noise check --run 20261101-01` prints `noise check OK: 4 samples`.
  - `"$PYTHON" -s -P -m pipeline.mocks.catalogs check --run 20261031-03` still prints `sample check OK: 2 catalogues`.
- **Outputs and compute** (additions to section 7):
  - **Outputs:** the run folder `$PZDC_OUTPUT/data/mocks/20261101-01/` and its record `$PZDC_OUTPUT/records/mocks/20261101-01/record.json`. No record is written for `20261031-03`.
  - **Compute:** at most two identification jobs and two noise jobs of 8 CPUs, 14 GB and 2 h each, that is 0.25 node-hours on top of what steps 1–3 used.
- **Rules and stops.** Section 8's fixed-choice rule now also covers step 3b's candidates, thresholds and stages: never change them after any value is computed. Never write into `20261031-03`. Stop in any of these cases:
  - `identify` chooses no candidate at any stage (after its report is written);
  - a map or truth file differs from its recorded sha256;
  - the closure test fails.

## 6. Acceptance

Each line is a command and its expected result; each starts with `cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c07_mocks && . ./ENV.sh && `.

- `ruff check pipeline tests` reports no errors.
- `"$PYTHON" -s -P -m pytest` passes, with more tests than the step-1 baseline.
- `git diff --stat "$(git merge-base development HEAD)"..HEAD` lists only files from section 4 and `documents/tasks/c07_mocks.md`.
- `"$PYTHON" -s -P -m pipeline.mocks.catalogs check --run 20261031-03` prints `sample check OK: 2 catalogues`.
- `"$PYTHON" -s -P -m pipeline.mocks.noise identify --run 20261031-03` was run once in step 3 and exited 0 (a candidate chosen). It is not run again: report its exit code from step 3.
- `"$PYTHON" -s -P -m pipeline.mocks.noise check --run 20261031-03` prints `noise check OK: 4 samples`.
- `git status --short --ignored` shows only `!!` lines for `.ruff_cache/` and `__pycache__/` folders, and nothing uncommitted.

## 7. Outputs and compute

- **Output run folder, with its exact id** (new; this card creates it): `$PZDC_OUTPUT/data/mocks/20261031-03/` (`<name>_truth.hdf5` ×2, `sample.json`, `maps/` with `manifest.json`, `noise_identification.json`, `<name>_<depth>.hdf5` ×4, `noise_check.json`; about 1 GB) and its record `$PZDC_OUTPUT/records/mocks/20261031-03/record.json`.
- **Scratch:** `/pscratch/sd/y/yhzhang/DESC-PZDC/work/c07_mocks/` (`progress.log`, `sources.json`, `inventory.json`), `/pscratch/sd/y/yhzhang/DESC-PZDC/cache/sources/c07/` (the wheel and its unpacked copy); Slurm logs in `$PZDC_LOGS`. Temporary and cache files that `ENV.sh` places inside the project folder (pip's cache, pytest's `tmp_path`, bytecode) are allowed.
- **Compute:** Slurm, QOS `shared`, two jobs of 8 CPUs and 14 GB (15 GB would make the shared QOS raise them to 9 CPUs) for at most 2 h each, at most one resubmission each after a fix: at most 4 × 2 h × 8/256 = 0.25 node-hours. Tests, `check`, `maps` and `identify` run on the login node.

## 8. Card-specific rules

AGENTS.md section 4 always applies. In addition:
- No fold file, fold product, training file, validation file or challenge label is opened, hashed or read, so neither `pipeline.data.folds --verify` nor `catalog.verify_snapshot` is run. The public test files are read only for positions and photometry, as section 3 says, in step 3 and in `noise check`'s diagnostic. The mocks' own redshifts are this card's labels and are read.
- The files, cuts, sample sizes, seeds, candidates, thresholds and the identification rule of steps 2–3 are fixed. Never change them after any value is computed, and never try another candidate, file set or threshold to make the identification pass: report what happened instead.
- The full Cardinal and Flagship catalogues are not mocks and are never read. Diffsky and CosmoDC2 are read only from the folders in section 3.
- Nothing from `pz-rail-astro-tools` is installed, imported or run; its unpacked source is only read. Never install anything anywhere.
- No value that this card computes from the mocks, the maps or the test files (counts after the cuts, match fractions, identified parameter values, depths, error ratios or other diagnostics) in the repository, a commit message, a log line or the report: they stay in the run folder on CFS. Allowed outside it: the input metadata in `work/c07_mocks/inventory.json` and `sources.json` (file names, sizes, dataset and column names, dtypes, the input files' row counts, the Diffsky `metaData`, and the wheel's name, version and sha256), the test-suite count in the report, and the chosen candidate's letter.
- Every real run (`sample`, `maps`, `apply`) starts from a clean, committed tree. A rerun needs a new run id, which needs the user's approval.

## 9. Stop conditions

Stop, commit what you have, fill in the report and hand back when:
- `ENV.sh` prints a message, or a package is missing;
- an acceptance check fails and the fix is outside this card's files;
- a step needs a path that sections 3, 4 or 7 do not list, or anything on the denylist;
- the node-hour budget would be exceeded;
- SSH to Perlmutter is refused, or the certificate has less than 3 hours left before a long step (only when running from the Mac: `ssh-keygen -L -f ~/.ssh/nersc-cert.pub | grep Valid`);
- anything would be pushed, posted, uploaded, sent or deleted;
- a step-1 check fails, the output folder already exists, or a column named in section 3 is missing;
- `identify` chooses no candidate (after the report of step 3);
- the vectorised error model differs from photerr beyond the step-3 tolerance;
- a Slurm job fails twice.

## 10. Report (filled in by the worker)

- **Status:** done / partial / blocked.
- **Base commit and commits:**
- **What changed:**
- **Commands run** (exact, in order):
- **Results:** the record paths, and pass or fail for each acceptance check. No metric values or figures: they stay in the records on CFS.
- **Deviations from the card, and why:**
- **Open questions for review:**
