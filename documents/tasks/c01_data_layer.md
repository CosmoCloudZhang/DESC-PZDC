# c01_data_layer: run records, data layer, folds and harness-layout validation files

## 1. Branch and worktree

- Branch `card/c01_data_layer`, from the `development` commit that adds this card. The card was written against `development` at `4859f32`; if `development` has moved since, read `git log 4859f32..development` before starting. Record the actual base commit in the report.
- Worktree, created once (reuse it if it exists; never re-create, reset or remove it):

  ```bash
  git -C /pscratch/sd/y/yhzhang/DESC-PZDC/development worktree add /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer -b card/c01_data_layer development
  # every later command: cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && <command>
  ```

## 2. Goal

`pipeline/records.py` writes one record per run, and `pipeline/data/` reads the public files, recomputes the fixed folds bit for bit against the recorded hashes, excludes training rows that duplicate test objects, builds the shared features and writes fold-1 validation files in the challenge harness layout. Every later card trains, tunes and compares on these folds; this card also proves, on all 16 scenarios, that the NumPy-only duplicate exclusion and grouping that the shipped `runtime.py` will use give exactly the reference answer.

## 3. Context

- **Work plan:** the rules and design choices this card relies on, quoted here in full. The work plan is not in this repository; do not look for it elsewhere.
  - `pipeline/records.py`: "`write_record(stage, run, *, command, config, seeds, inputs, outputs, extra=None) -> Path`. Writes `$PZDC_OUTPUT/records/<stage>/<run>/record.json` with the command, configuration, seeds, `git describe --always --dirty --abbrev=40` of `$PZDC_CODE`, sha256 of each input and output (path to hash), sha256 of each file in `environments/railconda/`, host, start and end time. Refuses to overwrite."
  - Run ids: folds `data/folds/20261031-01/`; validation truth and inputs in the harness layout `data/evaluation/20261031-01/`; every record `records/<stage>/<run>/record.json`.
  - Labels (D6): task sets 1–2 use `spec`; task sets 3–4 use `specmany`, "the spectroscopic redshift where there is one, otherwise the many-band one inside the simulation's range".
  - Rows for the final models (D7): folds 0 and 1, labelled and not duplicates of test objects; the holdout (fold 2) stays untouched. This card only provides the fold codes.
  - R0 against R1 is judged on the validation fold; "task sets 3–4 are judged on spectroscopic validation rows only".
  - The shipped `runtime.py` (card `c02_runtime_template`, in parallel) imports no scipy and no `pipeline`. Its `duplicate_mask(train, test)` is "an exact join on the float32 values of ra, dec and the 9 magnitudes, NaN made canonical", and its `groups(train)` is "object_id plus exact (ra, dec) equality, NumPy only". "c01 proves that it equals the KD-tree version on all 16 scenarios": `duplicate_mask_exact` (with `exact_key`) and `groups_exact` in section 5.5 are exactly c02's `duplicate_mask` and `groups` (the order of test and training rows in the join does not matter).
  - Records: every CLI that writes a real run refuses to start when `git describe` ends in `-dirty`; a record never overwrites an existing one.
- **Earlier cards and their outputs:** none. `$PZDC_OUTPUT` does not exist yet; this card creates it.
- **Inputs (read-only):**
  - `$PZDC_PUBLIC/extracted/public/pz_challenge_taskset_{1..4}_{cardinal,flagship}_{training,test}_{1yr,10yr}.hdf5`, 32 files, listed with their sha256 in `$PZDC_PUBLIC/PROVENANCE/SHA256_EXTRACTED.txt` (32 lines `<sha256>  public/<file>`; that file's own sha256 is `d94dac14344eeb46bc1bba777ee02363bd57b6130bc555d880264ba6b78617b4`). Use no other copy of the public data.
  - Layout: flat root datasets, no groups, no attributes, no compression; training files 100000 rows, test files 20000.
    - All files: `mag_{u,g,r,i,z,y}_lsst`, `mag_{Y,J,H}_roman` and their `*_err` (float64), `ra`, `dec`, `object_id`.
    - Test (21 keys): `object_id` int64 (`arange(k*20000, (k+1)*20000)`; blocks repeat across files); `ra`, `dec` float64 for Cardinal, float32 for Flagship; no label or flag column.
    - Training: T1 22 keys (adds `redshift`); T2 28 (adds `redshift` and the flags `DEEP2_LSST, DESI_BGS, DESI_ELG_LOP, DESI_LRG, VVDSf02, zCOSMOS`); T3/T4 Cardinal 30 (adds `redshift_manyband` and `COSMOS` too); T3/T4 Flagship 29 (no `DESI_BGS`). Flags are float64 0/1; training `object_id` is float64; Flagship `ra`, `dec`, `redshift`, `redshift_manyband` are float32.
    - Non-detections are NaN jointly in magnitude and error; there are no sentinels and no ±inf; `mag_i_lsst` and Roman YJH are never NaN. Missing labels are NaN. Every T1/T2 row has a finite `redshift`; in T3/T4, `COSMOS == 1` exactly where `redshift_manyband` is finite.
    - Flagship T1–T3 training `object_id` values are ≥ 2^53 and collide. Never join on `object_id`; keep row order.
  - Constants and expected values come from DESC-PZDC v1 (`REGISTRY/LIMITS.json` sha256 `618a9f163942379b61bb1739584ca04ae8a2b460afa3c2340473083c69e9571d`, `REGISTRY/SPLIT.json` sha256 `933302eb51d261a68805d68acc4b7bf1f5ce4abfffdfe307066696ce0893e63e`) and are quoted in full below. v1 lives on purgeable scratch: you need none of its files.
  - Pre-check (read-only, 30 October): the algorithms of section 5, run on all 16 scenarios, reproduce every count and hash in section 5.1, the summary hash and the combined file hash of section 6; `duplicate_mask_exact` equals `duplicate_mask` and `groups_exact` equals `groups` element by element. A mismatch therefore means a bug in your code, never in the data.
- **Denylist** (never list, read or use): the organisers' data area, `nz_reserved.tgz` and any reserved or hidden truth, the full Cardinal and Flagship truth catalogues, v1's quarantined holdout products, and `admin_utils.evaluate_submission`, `run_submission` and `cleanup_submission_files`. Also: v1's fold files (`$PZDC_PRODUCTS/SPLIT/`) and v1 code are never inputs, imports or copy sources; the folds are recomputed.

## 4. Files

- **May create or change:** `pipeline/records.py`; `pipeline/data/__init__.py`, `scenarios.py`, `catalog.py`, `labels.py`, `folds.py`, `features.py`, `truth.py`; `config/data.toml`; `tests/test_records.py`, `tests/test_data_config.py`, `tests/test_data_scenarios.py`, `tests/test_data_catalog.py`, `tests/test_data_labels.py`, `tests/test_data_folds.py`, `tests/test_data_features.py`, `tests/test_data_truth.py`.
- **Always allowed:** section 10 of this card.
- **Must not change:** everything else, and always `ENV.sh`, `AGENTS.md`, `CURRENT.md`, `pyproject.toml`, `config/entries.toml`, `pipeline/paths.py` and `tests/test_environment.py`.

## 5. Steps

**5.0 Style.** Follow AGENTS.md section 5 and `pipeline/paths.py`: `import numpy as np`, `pathlib`, full type hints, docstrings with `Arguments` / `Returns` / `Raises` sections and one-line prose paragraphs, short step comments, lower-case snake_case. A blank line inside a function, loop or `with` body keeps the body's indentation (as `pipeline/paths.py` line 96); never run `ruff format`, `black` or any formatter, and never trim trailing whitespace in `.py` files. Runnable modules (`folds.py`, `truth.py`) keep dispatch in `def main(argv: list[str] | None = None) -> int` and end with `if __name__ == "__main__":` / `raise SystemExit(main())`. scipy and h5py may be imported at module top; `records.py` and `scenarios.py` import only the standard library and `pipeline.paths`. The code blocks below are compressed: write one statement per line (ruff `E7` rejects `;`, `if x: y` and assigned lambdas). Commit after each step that passes `ruff check pipeline tests` and `"$PYTHON" -s -P -m pytest`.

**5.1 `config/data.toml`**, loaded by `pipeline/data/__init__.py:load_config(path: Path | None = None) -> dict` (`tomllib`, default `paths.code() / "config" / "data.toml"`). Tables, in this order:
- `[snapshot]`: `checksums = "PROVENANCE/SHA256_EXTRACTED.txt"`, `checksums_sha256` (above).
- `[limits]`: `source_sha256` (the LIMITS.json hash above); then `[limits.m1."1yr"]` and `[limits.m1."10yr"]`, verbatim:

  ```toml
  [limits.m1."1yr"]
  u = 25.65628977366331
  g = 26.87873849953088
  r = 26.643705761236603
  i = 26.09679867080193
  z = 25.403078994205828
  y = 24.534601402539383
  Y = 28.236741632575836
  J = 28.136516609946366
  H = 28.14070087427884

  [limits.m1."10yr"]
  u = 26.727674334826055
  g = 28.02208082639475
  r = 27.967466824465966
  i = 27.36379590813405
  z = 26.76412091473151
  y = 25.822912324378454
  Y = 28.236741632575836
  J = 28.136516609946366
  H = 28.14070087427884
  ```
- `[folds]`: `summary_sha256 = "933302eb51d261a68805d68acc4b7bf1f5ce4abfffdfe307066696ce0893e63e"`.
- `[folds.expected.<v1_name>]`, 16 tables in scenario order, 23 keys each: the 17 summary keys in this order, `seed, n_rows, n_leak, n_groups, n_multi_row_groups, n_excluded, n_excluded_spec, n_excluded_manyband, n_train, n_train_spec, n_train_manyband, n_valid, n_valid_spec, n_valid_manyband, n_holdout, n_holdout_spec, n_holdout_manyband`, then `n_strata`, then `fold_sha256, leak_sha256, group_sha256, stratum_sha256, file_sha256`. Values, columns in exactly that order:

  ```text
  # v1_name       seed n_rows n_leak n_groups n_multi_row_groups n_excluded n_excluded_spec n_excluded_manyband n_train n_train_spec n_train_manyband n_valid n_valid_spec n_valid_manyband n_holdout n_holdout_spec n_holdout_manyband n_strata
  T1_CARDINAL_1YR   415292696 100000 593 100000    0 593 593  0 63603 63603     0 15910 15910    0 19894 19894     0  5
  T1_CARDINAL_10YR  715000279 100000 635 100000    0 635 635  0 63585 63585     0 15902 15902    0 19878 19878     0  5
  T1_FLAGSHIP_1YR  1278950163 100000 587  99589  411 587 587  0 63622 63622     0 15898 15898    0 19893 19893     0  5
  T1_FLAGSHIP_10YR   37495165 100000 557  99563  436 557 557  0 63641 63641     0 15906 15906    0 19896 19896     0  5
  T2_CARDINAL_1YR  1321390234 100000 113 100000    0 113 113  0 63944 63944     0 15973 15973    0 19970 19970     0 22
  T2_CARDINAL_10YR 1302177172 100000 108 100000    0 108 108  0 63941 63941     0 15977 15977    0 19974 19974     0 22
  T2_FLAGSHIP_1YR    37564054 100000  93  99656  343  93  93  0 63949 63949     0 15985 15985    0 19973 19973     0 23
  T2_FLAGSHIP_10YR  624672058 100000  83  99689  309  83  83  0 63958 63958     0 15992 15992    0 19967 19967     0 22
  T3_CARDINAL_1YR    80004125 100000 124 100000    0 124  80 43 63926 41478 22248 15985 10369 5565 19965 12949  6955 29
  T3_CARDINAL_10YR 1889354065 100000 100 100000    0 100  58 42 63950 40544 23205 15982 10132 5800 19968 12660  7247 28
  T3_FLAGSHIP_1YR   943661592 100000 102  96872 2915 102  45 57 63948 30372 33357 15985  7588 8341 19965  9454 10445 26
  T3_FLAGSHIP_10YR 1211848951 100000  88  96845 2952  88  31 57 63958 29120 34595 15981  7267 8657 19973  9118 10782 25
  T4_CARDINAL_1YR   986101663 100000 133 100000    0 133  91 42 63931 42313 21444 15979 10581 5355 19957 13209  6695 28
  T4_CARDINAL_10YR  329047311 100000 124 100000    0 124  94 30 63936 41342 22414 15979 10329 5604 19961 12907  7000 28
  T4_FLAGSHIP_1YR  1849759130 100000  81 100000    0  81  32 47 63956 29971 33772 15984  7488 8444 19979  9360 10553 26
  T4_FLAGSHIP_10YR 1799025844 100000  84 100000    0  84  39 45 63958 29230 34492 15981  7303 8619 19977  9129 10776 26
  ```

  ```text
  T1_CARDINAL_1YR  fold=35a4c3159fea389357a2a208c2b949193dae0a25f3d0913ebbd70fbdee36d6ef leak=0d635b8cda9ef741d12b890df82b03419ba560d74d60f5cc4e57476709649626 group=baa5f49fbad78af4964d9ec7eaf2d6327b2d2ca1f4dcf54e2394dfff2e36d58e stratum=2b41d24e0dad5a884a18a8b83d97d09799781ed3fc73e9c0086dee75b368ae2d file=1796c1e87d84147b3ca983db70d64e7184d4627eb6c7b26d86a7064bd181cae9
  T1_CARDINAL_10YR fold=570dad4d1a5f255b7c8a1554f790324b92dfdd1e9dbc6867e1699ea5ebd36cc9 leak=b1e10e11d65a01e7bb034b41e60ab708c557403c8c26259ed8baf36c8e5bace0 group=baa5f49fbad78af4964d9ec7eaf2d6327b2d2ca1f4dcf54e2394dfff2e36d58e stratum=54244328c14a2ebb51d5bdb1a04e78d4eb65bcd4e7df64addbd57b2e32252986 file=297ebb821530efd93b91bfdb52d6960416a1ef66dd711f04d261f9ec5fe93726
  T1_FLAGSHIP_1YR  fold=e5e06f8a6b2cd33aa2c65d6367c1a87914395a58e6d704f99ee28bd24b484cc1 leak=702f93b8e2e126bd3c461312a1ca34faee1be247bb348e9dcce0e89c84510511 group=c875e4cd839f12ba8d829b4eeb533c5ab80ffe05fa53dfb9b3249422fbb79f07 stratum=3158ab69c237661c484102df8872b0b8efeccc5be13603605850286eea08c756 file=ec7484a9a1f4187eb5702a17acbabb032c85dbbb251528853c3cc9717ff3d9ba
  T1_FLAGSHIP_10YR fold=9378f3e0cf009d978df07849bd8b3c24be5907cd68b7ff2705aa84f0a8a04ec5 leak=bc34e591ba717d6eafd8f641317ac0886c5f02dd4552357fb120616df870e069 group=90a129d0cb26a1cb23c05b5b49890ea4f5c66629dabbec91fc7ff76412e2528e stratum=974fb1731e84555b34e09ac2d7e213d2bf98e969501d2877f6e9d58cd4428b5d file=2180e0a8748c48f7e36ade61e8d79b61a71f658a854713485664b1a6bd4a1c4a
  T2_CARDINAL_1YR  fold=127e3706d1f55eb62e9298fa61d5b6bd48e03f8338a3f3ecd71eabbe10013cc2 leak=3eba86c0f9996a82324a4d1569a9bc8b80dcfb15ecf9d65f0e2fe87d0a83c057 group=baa5f49fbad78af4964d9ec7eaf2d6327b2d2ca1f4dcf54e2394dfff2e36d58e stratum=4cd3b7beb3f265f42077b602516f046e9db5931f444db1e91982353f8d19ef91 file=ef44a1c7f19537defe729c835a1412a78fabef211d0807603d3216fb94dcdbbc
  T2_CARDINAL_10YR fold=1f0c3e9f76061688071711f2e3a9c0b5777fea348a3d2181d342284038dd43b6 leak=eab1377c3308659f93e4e21fa6cca0a42601756fcff3133bec7c421fb2bdeb8a group=baa5f49fbad78af4964d9ec7eaf2d6327b2d2ca1f4dcf54e2394dfff2e36d58e stratum=e3ba1de1f2681f69c0b8f87e93a26f62420425fb9c83869b61d664510110ce79 file=8738c2a46659b67c20c654a3ec5313ecc7d84d3a54e2edc2e38ece7807f6e087
  T2_FLAGSHIP_1YR  fold=347202606707003fed1d4c6496225c91eefb49d83f6c041c04d7a2baf3cdd7ca leak=c26612bf590c04689fd4646bc2649d2333e3adc22e459993666c6fb37ab5b327 group=ea75776e6e818a210b1fe2e6466a85750f4a3d72d271033ef4c506bcaba9cd48 stratum=296b9916cdccfe3d9bdf7ebf20f9b1e8c0e45d28e7b173c01ccad2152ad0823f file=fbd3d68d962627db7bfd4507a8cc953ac675653912af3d91a921fd109b24ee38
  T2_FLAGSHIP_10YR fold=b636205654caa83483685738ce2232d3ac22457cb9b8a2c6136af04130a92805 leak=6ac0e28dbb3f8a214e22ba9194160ca3895c06c903818faeca9710455c3a7b0e group=1e33910f53fb3c58746c948d665a5aa64363dbffc7bcf68b69e97c58d20d3bc8 stratum=c88c74661c106516d2fc2c8fec49787973eda926eefbb0bc2032e9940b41604d file=131a8adf422b4fed3712afd784cfec3c2a5751182f4078ceb3197e1144953a69
  T3_CARDINAL_1YR  fold=65df8a7ee95e8fb44de21dabf980973013ceeec827d1731ae927d70a3e67a75a leak=aa18641f435f9ba965742f2e4af559f38b4f58d6b5539eec44aa2a523ec2c437 group=baa5f49fbad78af4964d9ec7eaf2d6327b2d2ca1f4dcf54e2394dfff2e36d58e stratum=dce9bce9b92d184420493a370138c8b56a5d78b2389c4793bd66f8b9c626d591 file=b4ebd2cac4133b8847654a8b641def2742d6fb7947821752d7c910feaa6a8ed2
  T3_CARDINAL_10YR fold=3042a949bc52a9d459c7ada53905469a610fbcab4822c54af3e4dcfcf9951ab6 leak=d834371c0c90aa8551e54ff9835a6f68ca800370abefb2225f26e5981b6de643 group=baa5f49fbad78af4964d9ec7eaf2d6327b2d2ca1f4dcf54e2394dfff2e36d58e stratum=3a13eb9d8d72814066a8e3cd5447caf784285d31cd2c56ab82f3704b13dfd5e3 file=7446b02fac2f9d08ce96b7c71f53592ef5378b30bf70c88ece0509e73aa4e027
  T3_FLAGSHIP_1YR  fold=376dc8bac36a0db843371d229914d12495d515e98c4529fb2d82a0018555fda6 leak=cdfcef9a678f1e2ea415cd4e3108d7b67f3ee0ce0a43586a223b316699c3a568 group=0e853f1754b2d0efcf1728fb01cda00adfcab9d5c633e32393c6e2f9ce13f3ba stratum=c69acd182e4924ec8c7f2aec4a2e7ca816833a57e9ddd2cff25ba7da82dac5b3 file=9407b8ccb143c2c9f2f2d38eb3d6251154a1d3f599f65f65cb87ce8bedf248ac
  T3_FLAGSHIP_10YR fold=069d119d6ef78e9bf96716becb21167002495d31ca020c25deb797c5fb5496b8 leak=bde968fe3464322f26501c782de90a821b6614053f5dc5599c30bae2dd189ce6 group=96c19597c0ef871bf677ba5014754c8a48339d027b9449f3a0477abd0af7817f stratum=9614fc174400cad882c5083e6be41a7f4f84fba042c62ab52141a613e44c556b file=fe55b42054b1d8eea45826d521e8b25a168a76077314aa317bed2e789af636cf
  T4_CARDINAL_1YR  fold=f2a9f423145fcdc28532e6e44b11a9339ec7162b7f4c1c0797847d07d4f7a4c1 leak=66f1427be5b5a194567961af9c4bf9bcee69372197c44a9301a13b7950092804 group=baa5f49fbad78af4964d9ec7eaf2d6327b2d2ca1f4dcf54e2394dfff2e36d58e stratum=dcc2ea3a95797cd2bffe52f3ebf00f6e442e7e5b85f657ce1ba3f0e697a83fad file=683446108efff6615cd84b6bd90e616a7e42427ea3c11a340c03411def9be961
  T4_CARDINAL_10YR fold=0cb150e04bf5389806dd8caa3ffdc489a95e90bf3bbac4f37e3de1aa3b741c5d leak=cfe9107019f29d5d4c676e4d2f3a1a598315bd2e274ed455274fb9f04c745721 group=baa5f49fbad78af4964d9ec7eaf2d6327b2d2ca1f4dcf54e2394dfff2e36d58e stratum=fb4082a34103e1a3d9d40fe61d39f6584b7763f7f26320a16cdeb42fd5595b08 file=1e206702aadc2f1dee4162606a4028a4ec2deaa23e8ce95b54458bc31d8922e9
  T4_FLAGSHIP_1YR  fold=4a65cb0d3581ba7d8ecb437d3aec117dc28c348bdac6aa85b904b49c18063cab leak=bfdfe7f2ad76c89e57ed800ce64e4b51a1cb3eb4413961eece7bb5e5d20944f2 group=baa5f49fbad78af4964d9ec7eaf2d6327b2d2ca1f4dcf54e2394dfff2e36d58e stratum=ec38b99b64d06dafb8085c7ecfb7c31915294417a533e0ed09e9ec853ec5cb43 file=04b982c71ec9b187121061f438667c16840f8e9e675907690b347f81dc6782cf
  T4_FLAGSHIP_10YR fold=529ea9a0eef60bad7529da7ef05e61fb2357de1c20093b05f66d4e7519c2cfb5 leak=df45bda5db54f97f59961e51c2ba3201ac02daf7f82b6e83836f2095d5e5cb27 group=baa5f49fbad78af4964d9ec7eaf2d6327b2d2ca1f4dcf54e2394dfff2e36d58e stratum=13a82d882f4df196a4559bf69c61e78d8217cc943bf2b410c73b85b6914eed8b file=83272d8d7954084badfd57087cde3f12f1c95faffd144ef12488203bc91e6cc8
  ```
- `[features.expected.<v1_name>.<survey>]`, 18 tables: `f16` and `e16` (`feature_hash` of `F` and `E` of the training file, section 5.6), `n_limited` (training rows limited per band, survey band order) and, for `rubin` only, `test_f16` (`feature_hash` of the test file's Rubin `F`). `c02_runtime_template` does not read this file; Claude compares c02's runtime features with these after both cards are merged:

  | v1 name | survey | `f16` | `e16` | `n_limited` | `test_f16` |
  |---|---|---|---|---|---|
  | T1_CARDINAL_1YR | rubin | 101c03bd90893034 | 520da9777f4f3e80 | [18036, 395, 0, 0, 0, 2] | 6ff540c479fdb9e6 |
  | T1_CARDINAL_10YR | rubin | 60f6018836aca9d2 | b497b528f1709210 | [6561, 2, 0, 0, 0, 0] | 74e7e555ceb82632 |
  | T1_FLAGSHIP_1YR | rubin | c03b9a77fd79e1db | 123f88af62cabc5b | [9773, 117, 0, 0, 0, 2] | feb159b6d7d31864 |
  | T1_FLAGSHIP_10YR | rubin | d52fcb0af946df4f | 39b640c345592124 | [3125, 0, 0, 0, 0, 0] | cb10025f3331d8d8 |
  | T2_CARDINAL_1YR | rubin | 7ddfee2645c8d32d | 3f65f3fc15e01e60 | [18202, 585, 1, 0, 4, 433] | d3499a09c345a44d |
  | T2_CARDINAL_10YR | rubin | da3186442a3f5c5f | d967c1383158f293 | [6176, 46, 0, 0, 0, 0] | 3c42a4b1ebd7e8e3 |
  | T2_FLAGSHIP_1YR | rubin | 48d1e2bc99bf4da7 | fb614395a5305a6c | [9678, 246, 0, 0, 1, 500] | fa31261e143673a7 |
  | T2_FLAGSHIP_10YR | rubin | af5f58f54c501b38 | 58327fdd117a073c | [2960, 6, 0, 0, 0, 0] | e038e044e491566d |
  | T3_CARDINAL_1YR | rubin | 8d569be437936741 | ab5cf23a52d2b5b1 | [30081, 5137, 1443, 0, 2827, 8414] | 9ca0b0a06397de68 |
  | T3_CARDINAL_10YR | rubin | 31b6e9f76292b212 | cc9296ed3e052fe6 | [17740, 639, 11, 0, 4, 647] | 890e4588cd43ced4 |
  | T3_FLAGSHIP_1YR | rubin | 8301edee9f459895 | 858b32938c08e339 | [27577, 3645, 1155, 0, 5449, 14452] | 8aae965f710089c9 |
  | T3_FLAGSHIP_10YR | rubin | 822552eabd8762b5 | e2948ccf4dd20719 | [10862, 261, 1, 0, 4, 1393] | d675165aeb0c0002 |
  | T4_CARDINAL_1YR | rubin | 891c3f11c6f1e5a2 | 9ae8d84bc3c2ccae | [29137, 4106, 982, 0, 2926, 7765] | 921c1b622d00eee8 |
  | T4_CARDINAL_10YR | rubin | 0fa35e655d8633b6 | 57088964048232e4 | [16154, 492, 19, 0, 1, 573] | b76c9e0a15a0684d |
  | T4_FLAGSHIP_1YR | rubin | 67dfb12f2e7f47d5 | e26e5e319dc04a29 | [25808, 2550, 665, 0, 5822, 14273] | 8432dc56ba96c665 |
  | T4_FLAGSHIP_10YR | rubin | dac187d16a51b67b | 879643f56ab5fa54 | [9399, 185, 0, 0, 2, 1353] | 2021e2f9fbbfc029 |
  | T2_FLAGSHIP_10YR | rubin_roman | 078b641ab8b67f90 | f5e353b7639a5176 | [2960, 6, 0, 0, 0, 0, 0, 0, 0] | |
  | T3_FLAGSHIP_10YR | rubin_roman | cf8e5c47ca49bbce | e2aad64727ba88eb | [10862, 261, 1, 0, 4, 1393, 0, 0, 0] | |

  Never edit an expected value to make a check pass; the only allowed correction is a transcription error against this card.

**5.2 `pipeline/records.py`** (standard library and `pipeline.paths` only):
- `STARTED = datetime.datetime.now(datetime.UTC)`, set when the module is first imported (CLIs import it at the top, so it marks the run's start); `sha256_file(path: Path) -> str` (1 MiB chunks); `git_describe(code: Path) -> str` (`git -C <code> describe --always --dirty --abbrev=40`, `RuntimeError` on failure); `environment_hashes(code: Path) -> dict[str, str]` (every regular file in `<code>/environments/railconda/`, sorted by name, keyed `environments/railconda/<name>`; 5 files today).
- `write_record(stage: str, run: str, *, command: Sequence[str], config: Mapping[str, Any], seeds: Mapping[str, int], inputs: Iterable[Path], outputs: Iterable[Path], extra: Mapping[str, Any] | None = None) -> Path`:
  - target `paths.run_folder("records", stage, run) / "record.json"`; raise `FileNotFoundError` before writing anything if an input or output is missing; create the folder with `parents=True, exist_ok=True`; open the file with mode `"x"` (an existing record raises `FileExistsError`: never overwrite);
  - exactly these 14 keys, in this order: `stage`, `run`, `command` (list), `config`, `seeds`, `git` (`git_describe(paths.code())`, that is of `$PZDC_CODE`), `started` and `finished` (UTC, `isoformat(timespec="seconds")`), `host` (`socket.gethostname()`), `python` (`sys.version`), `inputs` and `outputs` (`{str(Path(p).absolute()): sha256}` in the given order; never `resolve()`, which would rewrite the `/global/cfs/cdirs/lsst/groups/MCP` link), `environment` (`environment_hashes(paths.code())`), `extra` (`{}` when None). This is the one record schema of the project: `c02_runtime_template`, which runs before this card is merged, writes the same keys in the same order with a private copy, so add no other key;
  - `json.dump(record, file, indent=2, default=str)` plus a final newline; return the path. CLIs pass `command=list(sys.orig_argv)`.

**5.3 `pipeline/data/scenarios.py` and `catalog.py`.**
- `scenarios.py`: `TASKS = (1, 2, 3, 4)`, `SIMULATIONS = ("cardinal", "flagship")`, `DEPTHS = ("1yr", "10yr")`, `GLOBAL_SEED = 20261027`. `@dataclass(frozen=True) class Scenario(task: int, simulation: str, depth: str)` with properties `key` = `f"taskset_{task}_{simulation}_{depth}"` and `v1_name` = `f"T{task}_{simulation.upper()}_{depth.upper()}"`, `file_name(split)` = `f"pz_challenge_taskset_{task}_{simulation}_{split}_{depth}.hdf5"` (`split` is `"training"` or `"test"`, else `ValueError`) and `public_path(split)` = `paths.public() / "extracted" / "public" / file_name(split)`. `scenarios(tasks=None) -> list[Scenario]` in nested order task, simulation, depth (the tuples above; this order makes `summary.json` byte-identical). `parse(name) -> Scenario` accepts a key or a v1 name, else `ValueError`. `derive_seed(*keys) -> int`: `text = "|".join(str(k) for k in (GLOBAL_SEED, *keys))`; `value = 0`; for each character `value = (value * 131 + ord(character)) % (2**31 - 1)`. The fold seed is `derive_seed("split", task, simulation, depth)`: `"20261027|split|1|cardinal|1yr"` gives 415292696, and `(4, "flagship", "10yr")` gives 1799025844. Here "scenario" is the triple; the evaluator calls the depth a scenario.
- `catalog.py`: `LSST_BANDS = ("u", "g", "r", "i", "z", "y")`, `ROMAN_BANDS = ("Y", "J", "H")`, `SURVEYS = {"rubin": LSST_BANDS, "rubin_roman": LSST_BANDS + ROMAN_BANDS}`, `SURVEY_FLAGS = ("DEEP2_LSST", "DESI_BGS", "DESI_ELG_LOP", "DESI_LRG", "VVDSf02", "zCOSMOS", "COSMOS")` (order matters for strata), `LABEL_COLUMNS = frozenset({"redshift", "redshift_manyband", *SURVEY_FLAGS})`, `N_TRAINING = 100000`, `N_TEST = 20000`, `N_TEST_KEYS = 21`. Functions: `magnitude_column(band)` = `f"mag_{band}_{'roman' if band in ROMAN_BANDS else 'lsst'}"`; `error_column(band)` = that plus `"_err"`; `photometry_columns()` (the 9 magnitudes, ugrizyYJH); `read_catalog(path, columns=None) -> dict[str, np.ndarray]` (`{key: file[key][...]}` in the file's key order, or only `columns` with `KeyError` for a missing one; native dtypes); `read_training(s)` (`ValueError` unless every column has 100000 rows); `read_test(s)` (`RuntimeError` if any `LABEL_COLUMNS` key exists, `ValueError` unless 21 keys of 20000 rows); `write_catalog(path, columns)` (`FileExistsError` if the path exists; `h5py.File(path, "w")`, `create_dataset(name, data=array)` in the given order with default options, no attributes); `unit_vectors(ra, dec)` (cast to float64 first, radians, `(N, 3)` rows `[cos d cos a, cos d sin a, sin d]`); `verify_snapshot(root=None, *, checksums_sha256=None) -> dict[str, str]` (root defaults to `paths.public()`; when given, the checksums file must hash to `checksums_sha256`; it must list exactly the 32 `public/<file_name>` entries of the 16 scenarios × 2 splits; each `root/"extracted"/<entry>` must hash to its line; `RuntimeError` on any mismatch, missing or extra entry; returns `{file_name: sha256}`; use `records.sha256_file`).

**5.4 `pipeline/data/labels.py`.** `REDSHIFT_MAX = {"cardinal": 2.35, "flagship": 3.0}`, `MANYBAND_WEIGHT = 0.5`, `SOURCE_NONE, SOURCE_SPEC, SOURCE_MANYBAND = -1, 0, 1`, `POLICIES = ("spec", "specmany")`, `LABEL_POLICY = {1: "spec", 2: "spec", 3: "specmany", 4: "specmany"}` (D6). `policies(task)` is `("spec",)` for T1–T2 and `("spec", "specmany")` for T3–T4. `quality_weight(source, lam=MANYBAND_WEIGHT)`: 1.0 for source 0, `lam` for 1, 0.0 otherwise. `survey_flags(train) -> (list[str], (N, 7) bool)`: `value > 0.5`, `False` for an absent column. `labels(train, simulation, policy) -> (redshift float64, source int8, keep bool)`, verbatim:

```python
if policy not in POLICIES: raise ValueError(...)
spec = np.asarray(train["redshift"], dtype=np.float64)
redshift = np.full(len(spec), np.nan); source = np.full(len(spec), -1, dtype=np.int8)
has_spec = np.isfinite(spec); redshift[has_spec] = spec[has_spec]; source[has_spec] = 0
if policy == "specmany" and "redshift_manyband" in train:
    many = np.asarray(train["redshift_manyband"], dtype=np.float64)
    use = ~has_spec & np.isfinite(many) & (many >= 0) & (many <= REDSHIFT_MAX[simulation])
    redshift[use] = many[use]; source[use] = 1
keep = source >= 0
```

`labels(..., "specmany")` must work on T1/T2 files (it equals `spec` there): the strata use it for every task set. In T3/T4, 270–373 many-band rows per file lie outside `[0, REDSHIFT_MAX]` and stay unlabelled; they keep their fold.

**5.5 `pipeline/data/folds.py`.** `FOLDS = {"excluded": -1, "train": 0, "valid": 1, "holdout": 2}` and `FRACTIONS = {"holdout": 0.20, "valid": 0.16}` (dict order is serialised), `DUPLICATE_TOLERANCE_ARCSEC = 1.0e-3`, `chord(tolerance) = 2 * np.sin(np.radians(tolerance / 3600.0) / 2)`. `@dataclass class FoldResult`: `fold` int8, `group` int64, `stratum` int64, `leak` bool, `seed` int. Ravel every `return_inverse` result. Port these verbatim:

```python
def groups(train, tolerance=DUPLICATE_TOLERANCE_ARCSEC):        # reference (scipy); n = len(train["ra"])
    _, inverse = np.unique(np.asarray(train["object_id"]), return_inverse=True)
    order = np.argsort(inverse, kind="stable"); same = inverse[order][1:] == inverse[order][:-1]
    rows, cols = [order[1:][same]], [order[:-1][same]]
    pairs = cKDTree(unit_vectors(train["ra"], train["dec"])).query_pairs(chord(tolerance), output_type="ndarray")
    if len(pairs): rows.append(pairs[:, 0]); cols.append(pairs[:, 1])
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    return connected_components(graph, directed=False)[1].astype(np.int64)

def groups_exact(train):                                        # runtime algorithm (NumPy only)
    _, by_id = np.unique(np.asarray(train["object_id"]), return_inverse=True)
    position = np.stack([np.asarray(train["ra"], np.float64), np.asarray(train["dec"], np.float64)], axis=1)
    _, by_position = np.unique(position, axis=0, return_inverse=True)
    label = np.arange(n, dtype=np.int64)
    repeat at most n times (else RuntimeError):
        smallest = np.full(by_id.max() + 1, n, np.int64); np.minimum.at(smallest, by_id, label); new = smallest[by_id]
        smallest = np.full(by_position.max() + 1, n, np.int64); np.minimum.at(smallest, by_position, new); new = smallest[by_position]
        if np.array_equal(new, label): break
        label = new
    return np.unique(label, return_inverse=True)[1].astype(np.int64)

def strata(train, simulation):
    _, source, _ = labels(train, simulation, "specmany")          # always specmany
    _, flags = survey_flags(train)
    primary = np.where(flags.any(axis=1), np.argmax(flags, axis=1), -1)
    magnitude = np.asarray(train["mag_i_lsst"], dtype=np.float64)   # all 100000 rows, duplicates included
    quintile = np.searchsorted(np.quantile(magnitude, [0.2, 0.4, 0.6, 0.8]), magnitude)
    return np.unique(np.stack([source, primary, quintile], axis=1), axis=0, return_inverse=True)[1]

def duplicate_mask(train, test, tolerance=DUPLICATE_TOLERANCE_ARCSEC):   # reference (scipy)
    tree = cKDTree(unit_vectors(test["ra"], test["dec"]))
    distance, index = tree.query(unit_vectors(train["ra"], train["dec"]), k=1, distance_upper_bound=chord(tolerance))
    mask = np.isfinite(distance); candidate = np.where(mask)[0]
    for column in photometry_columns():
        a = train[column][candidate].astype(np.float32); b = test[column][index[candidate]].astype(np.float32)
        mask[candidate[~((a == b) | (np.isnan(a) & np.isnan(b)))]] = False
    return mask

def exact_key(catalog):                                         # (N, 11) uint32 view of float32 ra, dec, 9 magnitudes
    key = np.stack([np.asarray(catalog[k]).astype(np.float32) for k in ("ra", "dec", *photometry_columns())], axis=1)
    key[np.isnan(key)] = np.float32("nan")                       # one canonical NaN bit pattern
    key[key == 0] = np.float32(0.0)                              # -0.0 becomes 0.0
    return np.ascontiguousarray(key).view("<u4")

def duplicate_mask_exact(train, test):                          # runtime algorithm (NumPy only)
    a, b = exact_key(train), exact_key(test)
    _, inverse = np.unique(np.concatenate([a, b]), axis=0, return_inverse=True)
    in_test = np.zeros(inverse.max() + 1, dtype=bool); in_test[inverse[len(a):]] = True
    return in_test[inverse[:len(a)]]

def assign(train, test, s) -> FoldResult:
    seed = derive_seed("split", s.task, s.simulation, s.depth); generator = np.random.default_rng(seed)
    leak = duplicate_mask(train, test); group = groups(train); stratum = strata(train, s.simulation)
    first = np.unique(group, return_index=True)[1]; group_stratum = stratum[first]; size = np.bincount(group)
    group_fold = np.full(len(first), FOLDS["train"], dtype=np.int8)
    for label in np.unique(group_stratum):                         # ascending
        members = np.where(group_stratum == label)[0]; members = members[generator.permutation(len(members))]
        cumulative = np.cumsum(size[members]) / np.sum(size[members])
        group_fold[members[cumulative <= FRACTIONS["holdout"]]] = FOLDS["holdout"]
        valid = (cumulative > FRACTIONS["holdout"]) & (cumulative <= FRACTIONS["holdout"] + FRACTIONS["valid"])
        group_fold[members[valid]] = FOLDS["valid"]
    fold = group_fold[group]; fold[leak] = FOLDS["excluded"]
    return FoldResult(fold, group.astype(np.int64), stratum.astype(np.int64), leak, seed)
```

- `array_sha256(a, dtype)` = `hashlib.sha256(np.ascontiguousarray(np.asarray(a, dtype=dtype)).tobytes()).hexdigest()`, with `"<i1"` for fold, `"|u1"` for leak, `"<i8"` for group and stratum.
- `write_fold_file(path, r)`: `FileExistsError` if the path exists; `h5py.File(path, "w")`; `create_dataset` with default options in the order `fold`, `group`, `stratum`, `leak`; then attributes in the order `seed` (Python int), `folds` (`json.dumps(FOLDS)`), `fractions` (`json.dumps(FRACTIONS)`). `read_fold_file(path) -> FoldResult`.
- `summary_entry(r, train, simulation) -> dict`: `seed, n_rows, n_leak, n_groups` (`len(np.unique(group))`), `n_multi_row_groups` (`np.sum(np.bincount(group) > 1)`), then for each name in `FOLDS`: `n_<name>`, `n_<name>_spec` (source 0) and `n_<name>_manyband` (source 1), with `source` from `labels(train, simulation, "specmany")`; Python ints only.
- CLI `"$PYTHON" -s -P -m pipeline.data.folds --run <run>` (or `--verify <run>`; exactly one):
  1. exit 1 without writing if `records.git_describe(paths.code())` ends in `-dirty` (commit first; this also applies to rehearsals), if `paths.run_folder("data", "folds", run)` or its record exists, or if `verify_snapshot(checksums_sha256=...)` raises; then create the folder (`parents=True, exist_ok=False`);
  2. per scenario: `read_training`, `read_test`, `assign`, write `<s.key>.hdf5`; check against `[folds.expected.<v1_name>]` the 17 summary values, `n_strata = len(np.unique(stratum))`, the four array hashes and the file sha256; check `np.array_equal(duplicate_mask_exact(train, test), leak)` and `np.array_equal(groups_exact(train), group)`; check every `[features.expected.<v1_name>.<survey>]` entry (section 5.6); print one line per scenario with its failed checks;
  3. write `summary.json`: `{v1_name: summary_entry}` in scenario order, `json.dump(summary, file, indent=2)`, no trailing newline; its sha256 must equal `[folds].summary_sha256`;
  4. write `checks.json` (`indent=2`, final newline): `{"run", "passed", "exact_equivalence", "summary_sha256", "scenarios": {v1_name: {"key", "seed", "values": {...}, "checks": {name: bool}}}}`, where `checks` holds `seed, counts, n_strata, fold_sha256, leak_sha256, group_sha256, stratum_sha256, file_sha256, duplicate_exact_equal, groups_exact_equal` and one `features_<survey>` per expected table (all its keys match), and `values` the computed hashes, `n_strata`, `n_duplicate_exact` and the computed feature values;
  5. `write_record("folds", run, ...)` even when checks fail: `config` = `{"data_toml": load_config(), "folds": FOLDS, "fractions": FRACTIONS, "duplicate_tolerance_arcsec": ..., "global_seed": GLOBAL_SEED}`, `seeds` = `{v1_name: seed}`, `inputs` = the 32 public files (scenario order, training then test), the checksums file and `config/data.toml` (34), `outputs` = the 16 fold files, `summary.json` and `checks.json` (18), `extra` = `{"passed": ..., "exact_equivalence": ...}`;
  6. return 0 if every check passes, 1 if any reproduction check fails, 2 if only `duplicate_exact_equal` or `groups_exact_equal` fail.
- `verify(run: str) -> list[str]` (read-only; the failures, empty when all pass), used by `--verify <run>`, by `truth.py` and by every later card before it uses the folds (`folds.verify("20261031-01")`; keep this name and signature): the folder holds exactly the 16 `<key>.hdf5`, `summary.json` and `checks.json` (18 entries); every fold file hashes to `file_sha256`; `summary.json` hashes to `summary_sha256`; `checks.json` has `passed` and `exact_equivalence` true; the record exists, its `git` does not end in `-dirty`, and its output hashes equal the files. `--verify` prints `PASS` or each failure and exits 0 or 1.

**5.6 `pipeline/data/features.py`.** `ONE_SIGMA_ERROR = 2.5 * np.log10(2.0)` (0.752574989159953). `limits(depth) -> dict[str, float]` reads `[limits.m1.<depth>]`. `photometry(catalog, bands) -> (magnitude, error)`, both `(N, B)` float64 via `magnitude_column` / `error_column`. `fill(magnitude, error, depth, bands) -> (magnitude, error, limited)`, the one shared fill: `limit = np.array([limits(depth)[b] for b in bands])[None, :]`; copy both as float64; `limited = ~np.isfinite(magnitude) | (magnitude > limit)`; `magnitude = np.where(limited, limit, magnitude)`; `error = np.where(limited | ~np.isfinite(error), ONE_SIGMA_ERROR, error)`. `som_features(catalog, depth, survey="rubin") -> (F, names)`: bands `SURVEYS[survey]`, filled first, `k = bands.index("i")`, `F = np.concatenate([m[:, k:k + 1], m[:, :-1] - m[:, 1:]], axis=1)`, names `["mag_i", "u-g", "g-r", "r-i", "i-z", "z-y"]` (Rubin+Roman adds `"y-Y", "Y-J", "J-H"`). `feature_table(catalog, depth, survey) -> (F, E, names, n_limited)`: `F` as above, `E = np.concatenate([e[:, k:k + 1], np.sqrt(e[:, :-1] ** 2 + e[:, 1:] ** 2)], axis=1)`, names `feat_mag_i, feat_u_g, ...` (errors are `<name>_err`), `n_limited` = limited bands per row (int8); `ValueError` if `F` or `E` has a non-finite value. `feature_hash(x)` = first 16 hex characters of `sha256(np.ascontiguousarray(x, dtype="<f8").tobytes())`. The section 5.1 expectations hash `F` and `E` over all 100000 training rows (or 20000 test rows) in file order; `n_limited` there is `limited.sum(axis=0)` of `fill`.

**5.7 `pipeline/data/truth.py`.** `validation_catalogs(train, test, fold) -> (inputs, truth)`: `rows = np.flatnonzero((fold == 1) & np.isfinite(np.asarray(train["redshift"], dtype=np.float64)))` (training-file order; spectroscopic rows only in T3/T4); `inputs` has exactly the test file's 21 keys in its key order, `object_id = rows.astype(np.int64)` (row index in the public training file) and every other column `train[name][rows]` with the test file's dtype (`ValueError` otherwise); `truth` is `inputs` plus `redshift` (float64) and `training_row` (int64, equal to `object_id`). The evaluator reads only `redshift` and `mag_i_lsst` from a truth file named `pz_challenge_<taskset>_<sim>_test_<depth>.hdf5`.
- CLI `"$PYTHON" -s -P -m pipeline.data.truth --folds-run <folds-run> --run <run>` (or `--verify <run>` alone): exit 1 without writing if `records.git_describe(paths.code())` ends in `-dirty`, if `data/evaluation/<run>` or its record exists, or if `folds.verify(<folds-run>)` reports a failure; `verify_snapshot`; per scenario read training, test and the fold file, require `len(rows) == n_valid_spec`, write `validation_input/<s.file_name("test")>` and `validation_truth/<s.file_name("test")>` with `write_catalog`; write `summary.json` (`{key: {"n_rows", "folds_run", "rows_sha256": array_sha256(rows, "<i8")}}`, `indent=2`, final newline); `write_record("evaluation", run, ...)` with `seeds={}`, inputs the 32 public files, the checksums file, `config/data.toml`, the 16 fold files and the folds `summary.json` (51), outputs the 32 files and `summary.json` (33), `extra={"folds_run": ...}`; return 0 or 1.
- `verify(run) -> list[str]`, used by `--verify <run>`: 16 + 16 files and `summary.json`; per scenario the input keys and dtypes equal the public test file's, the truth keys are those plus `redshift` and `training_row`, the row count equals `n_valid_spec`, `object_id` is int64, strictly increasing and equal to `training_row`, `redshift` is finite, shared columns are equal between input and truth and equal to the training file at those rows, compared with `np.array_equal(a, b, equal_nan=True)` for float columns (non-detections are NaN in magnitude and error), and the fold file holds 1 there; the record exists, is not dirty and its output hashes match. `--verify` prints `PASS` or each failure and exits 0 or 1. Holdout files in this layout are not written by this card.

**5.8 Tests** (synthetic, built in `tmp_path`, never reading `$PZDC_PUBLIC` or `$PZDC_OUTPUT`; monkeypatch `PZDC_OUTPUT` / `PZDC_PUBLIC` where needed):
- records: the 14 keys in the section 5.2 order and no other, input/output hashes, the 5 environment hashes, `FileExistsError` on a second write, `FileNotFoundError` for a missing input; both CLIs exit 1 and write nothing when `records.git_describe` is monkeypatched to return a `-dirty` value;
- config: 16 `folds.expected` tables in scenario order with the 23 keys, 64-character lower-case hex hashes, `seed == derive_seed(...)`, `n_excluded == n_leak`, `n_excluded + n_train + n_valid + n_holdout == 100000`, 9 limits per depth, 18 feature tables;
- scenarios: order, key / v1 name / `parse` round trip, the two seeds above;
- catalog: `read_test` raises on a `redshift` column; `verify_snapshot` passes a good synthetic tree and raises on a changed, missing or extra file;
- labels: spec, specmany, an out-of-range many-band label, an unknown policy, quality weights, absent flags;
- folds: `groups` joins rows sharing an ID or within 1 mas, and `groups_exact` equals it on data with exact repeats and an ID-then-position chain; `duplicate_mask` flags a row with the same position and photometry (NaN matching NaN, -0.0 matching 0.0) but not one with a changed magnitude, and `duplicate_mask_exact` agrees; `assign` keeps every group in one fold, gives duplicates -1 and per-stratum fractions within one group of 0.20 and 0.16; fold-file round trip; `summary_entry` key order;
- features: NaN and fainter-than-m1 magnitudes become m1 with error 0.752574989159953; names and shapes for both surveys;
- truth: `validation_catalogs` row selection, keys, dtypes and `object_id == training_row`; `verify`-style equality passes on a synthetic case with NaN magnitudes.

**5.9 Rehearse on scratch.** Commit (both CLIs refuse a dirty tree), then run the CLIs one line at a time with `PZDC_OUTPUT` pointing at a new scratch work folder (`rehearsal-1`, then `-2`, `-3` after fixes; never delete one):

```bash
cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && PZDC_OUTPUT=/pscratch/sd/y/yhzhang/DESC-PZDC/work/c01_data_layer/rehearsal-1 "$PYTHON" -s -P -m pipeline.data.folds --run 20261031-01; echo "exit $?"
cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && PZDC_OUTPUT=/pscratch/sd/y/yhzhang/DESC-PZDC/work/c01_data_layer/rehearsal-1 "$PYTHON" -s -P -m pipeline.data.folds --verify 20261031-01; echo "exit $?"
cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && PZDC_OUTPUT=/pscratch/sd/y/yhzhang/DESC-PZDC/work/c01_data_layer/rehearsal-1 "$PYTHON" -s -P -m pipeline.data.truth --folds-run 20261031-01 --run 20261031-01; echo "exit $?"
cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && PZDC_OUTPUT=/pscratch/sd/y/yhzhang/DESC-PZDC/work/c01_data_layer/rehearsal-1 "$PYTHON" -s -P -m pipeline.data.truth --verify 20261031-01; echo "exit $?"
```

Each must print `exit 0`, and each `--verify` also `PASS`. On a failure, fix the code (never an expected value), commit and rehearse in the next folder.

**5.10 Real runs**, from a clean, committed tree (`git status --short` prints nothing; both CLIs refuse a tree whose `git describe` ends in `-dirty`, so edit no tracked file, section 10 included, until both runs have finished), once each, in this order, the second only after the first printed `exit 0`:

```bash
cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && "$PYTHON" -s -P -m pipeline.data.folds --run 20261031-01; echo "exit $?"
cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && "$PYTHON" -s -P -m pipeline.data.truth --folds-run 20261031-01 --run 20261031-01; echo "exit $?"
```

**5.11** Run section 6, fill in section 10, commit.

## 6. Acceptance

Each line is a command and its expected result. No command contains a single quote, so each can be passed unchanged as `ssh -x -o BatchMode=yes perlmutter '<command>'`.

- `cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && ruff check pipeline tests` reports no errors.
- `cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && "$PYTHON" -s -P -m pytest` passes.
- `cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && git status --short --ignored` shows only `!!` lines for `.ruff_cache/` and `__pycache__/` folders, and nothing uncommitted.
- `cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && "$PYTHON" -s -P -m pipeline.data.folds --verify 20261031-01; echo "exit $?"` prints `PASS` and `exit 0`.
- `cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && sha256sum "$PZDC_OUTPUT/data/folds/20261031-01/summary.json"` prints `933302eb51d261a68805d68acc4b7bf1f5ce4abfffdfe307066696ce0893e63e`.
- `cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && cd "$PZDC_OUTPUT/data/folds/20261031-01" && LC_ALL=C ls taskset_*.hdf5 | xargs sha256sum | sha256sum` prints `0aa4d04f27d80fa25e7e6b37e9f214e98648e0f7add8318c9cc927cc29cadba2  -` (the 16 `file=` hashes above, in name order).
- `cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && "$PYTHON" -s -P -c "import json, sys; c = json.load(open(sys.argv[1])); s = [x[\"checks\"] for x in c[\"scenarios\"].values()]; print(c[\"passed\"], c[\"exact_equivalence\"], sum(x[\"duplicate_exact_equal\"] for x in s), sum(x[\"groups_exact_equal\"] for x in s), sum(v for x in s for k, v in x.items() if k.startswith(\"features_\")))" "$PZDC_OUTPUT/data/folds/20261031-01/checks.json"` prints `True True 16 16 18`.
- `cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && "$PYTHON" -s -P -m pipeline.data.truth --verify 20261031-01; echo "exit $?"` prints `PASS` and `exit 0`.
- `cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && "$PYTHON" -s -P -c "import json, sys; s = json.load(open(sys.argv[1])); print(len(s), sum(v[\"n_rows\"] for v in s.values()))" "$PZDC_OUTPUT/data/evaluation/20261031-01/summary.json"` prints `16 198600`.
- `cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && "$PYTHON" -s -P -c "import json, sys; [print(r[\"stage\"], r[\"git\"].endswith(\"-dirty\"), len(r[\"inputs\"]), len(r[\"outputs\"]), len(r[\"environment\"])) for r in (json.load(open(p)) for p in sys.argv[1:])]" "$PZDC_OUTPUT/records/folds/20261031-01/record.json" "$PZDC_OUTPUT/records/evaluation/20261031-01/record.json"` prints `folds False 34 18 5` and `evaluation False 51 33 5`.

## 7. Outputs and compute

- **Output run folders** (new): `$PZDC_OUTPUT/data/folds/20261031-01/` (16 `<key>.hdf5`, `summary.json`, `checks.json`) with record `$PZDC_OUTPUT/records/folds/20261031-01/record.json`; `$PZDC_OUTPUT/data/evaluation/20261031-01/` (`validation_input/` and `validation_truth/`, 16 files each, `summary.json`) with record `$PZDC_OUTPUT/records/evaluation/20261031-01/record.json`.
- **Scratch work folders:** `/pscratch/sd/y/yhzhang/DESC-PZDC/work/c01_data_layer/rehearsal-<n>/`, n = 1 to 3, each used once as `PZDC_OUTPUT`.
- **Compute:** login node only, 0 node-hours, no `sbatch` or `srun`. Each CLI run takes a few minutes; the duplicate masks and groupings take under a second per scenario.

## 8. Card-specific rules

AGENTS.md section 4 always applies. In addition:
- The folds code reproduces v1 byte for byte. Do not "improve" it: no dropped duplicate rows before the strata, no other label source for the strata, no change of dtype, order, seed or write options.
- The holdout fold (2) is assigned, written, counted (the summary counts) and hashed only. No other statistic, plot or file is made on its rows.
- Test files are read for positions and photometry only: the duplicate exclusion, the recorded feature hashes and their column layout. The match only excludes rows; it never copies a label.
- If a value in `config/data.toml` differs from this card, the card wins. Never change an expected value to match a computed one.
- Real runs and rehearsals only from a clean, committed tree; both CLIs refuse a dirty one before writing anything. Never rerun a real run id: a real run that fails after creating its folder is reported, not repeated.
- Write only to the folders in section 7 and your worktree.

## 9. Stop conditions

Stop, commit what you have, fill in the report and hand back when:
- `ENV.sh` prints a message, or a package is missing;
- an acceptance check fails and the fix is outside this card's files;
- a step needs a path that sections 3, 4 or 7 do not list, or anything on the denylist;
- the node-hour budget would be exceeded;
- SSH to Perlmutter is refused, or the certificate has less than 3 hours left before a long step;
- anything would be pushed, posted, uploaded, sent or deleted;
- a reproduction check (seed, counts, `n_strata`, array or file hash, feature hash, summary hash, snapshot) still fails in `rehearsal-3`;
- `duplicate_mask_exact` or `groups_exact` differs from its reference in any scenario: report the scenario and the number of differing rows, and do not change either algorithm;
- `$PZDC_OUTPUT/data/folds/20261031-01`, `$PZDC_OUTPUT/data/evaluation/20261031-01` or one of their records already exists before your real run, or a real run exits non-zero (except a dirty-tree refusal that wrote nothing: commit, then run it again).

## 10. Report (filled in by the worker)

- **Status:** done.
- **Base commit and commits:** base `79db0ace75fad0298bf76a3c92ea56f799c85626`; branch `card/c01_data_layer`.
  - `5c28c9694a21b05cccc6d359db7fc58fb8a7a74e` Add card-pinned data configuration and loader
  - `39324034175cf8f318193400cb4f75fcead34a29` Record immutable run provenance and file hashes
  - `8e125e93856e3adeb1c9fd2cb4ca0f9aa74de791` Verify public catalogues and define fixed scenarios
  - `20b2e30cd41864c9e3d3384958ccd48191ab66ba` Select supplied spectroscopic and many-band labels
  - `a64e91f2d6acbce1490fe74f883eaf6c1c1b5c09` Reproduce fixed folds and verify immutable run products
  - `9755d00a9a8104bd4f88610d4d27226541f502fb` Build shared filled photometry and SOM features
  - `c4294d6de8ca242f9ec2120d82330a56cf20ddcb` Write and verify harness-layout validation catalogues
  - `b9788964a1c6d68e8c6abfc9389cfc1b487b16de` Check both data writers refuse dirty source trees
  - Both rehearsal and real records cite clean source `b9788964a1c6d68e8c6abfc9389cfc1b487b16de`. The final report is committed after these implementation commits.
- **What changed:** added the immutable 14-key run-record writer; card-pinned TOML configuration and loader; canonical scenarios and seeds; public catalogue and snapshot verification; supplied-label policies and quality weights; the exact reference and NumPy duplicate/group algorithms, fixed folds and read-only verifier; the one shared fill, feature/error tables and hashes; spectroscopic fold-1 inputs/truth in harness layout and their verifier. Added synthetic tests for every section 5.8 requirement, including both dirty-tree refusals and verifier tampering cases. Only the 17 authorized implementation/test/config files and this report changed.
- **Commands run** (exact execution/check commands, in step order):
  - SSH used `ssh -x -o BatchMode=yes perlmutter`; multiline edits and audits used `ssh -x -o BatchMode=yes perlmutter 'bash -s'` with scripts on stdin. Each post-bootstrap script began with the full card `cd` and `. ./ENV.sh` prefix shown below. Source-writing heredoc bodies are omitted from this audit; their resulting files are preserved in the listed commits. Read-only source reviews ran concurrently with preparation.
  - Startup: local `cat /Users/CosmoCloudZhang/Project/DESC-PZDC/AGENTS.md`; the initial prefixed remote AGENTS read found the card directory absent. Read the full development AGENTS and card, then used the exact section 1 creation command:

```bash
git -C /pscratch/sd/y/yhzhang/DESC-PZDC/development log --oneline 4859f32..development && git -C /pscratch/sd/y/yhzhang/DESC-PZDC/development worktree add /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer -b card/c01_data_layer development
```

  - Read `CURRENT.md` and the whole card in the new worktree; also read `pipeline/paths.py`, `pyproject.toml`, `tests/test_environment.py`, `ENV.sh`, and the full `git log 4859f32..development`. Reviewed new source and tests with `cat`/`sed`, and checked file scope with Git. Local `ssh-keygen -L -f /Users/CosmoCloudZhang/.ssh/nersc-cert.pub` confirmed more than 3 hours of certificate validity before long steps.

  - Step 5.1: Python stdin edit invocation.
    - Edit transport: `cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && "$PYTHON" -s -P -` for Python stdin edits, or the noted `cat > <allowed-file>` heredocs. No saved helper script or extra repository file was created.

```bash
cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && ruff check pipeline tests
cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && "$PYTHON" -s -P -m pytest
cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && git status --short --ignored && git add config/data.toml pipeline/data/__init__.py tests/test_data_config.py && git commit -m "Add card-pinned data configuration and loader"
```

    Result: Ruff PASS; full suite 8 passed.

  - Step 5.2: cat heredocs for pipeline/records.py and tests/test_records.py; 6 targeted tests passed.
    - Edit transport: `cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && "$PYTHON" -s -P -` for Python stdin edits, or the noted `cat > <allowed-file>` heredocs. No saved helper script or extra repository file was created.

```bash
cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && ruff check pipeline/records.py tests/test_records.py && "$PYTHON" -s -P -m pytest tests/test_records.py
cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && ruff check pipeline tests
cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && "$PYTHON" -s -P -m pytest
cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && git status --short --ignored && git add pipeline/records.py tests/test_records.py && git commit -m "Record immutable run provenance and file hashes"
```

    Result: Ruff PASS; full suite 14 passed.

  - Step 5.3: Python stdin edits; first targeted lint failed on escaped newlines in a generated synthetic fixture, fixed within the allowed test, then targeted lint and 14 tests passed; class blank-line indentation and line wrapping corrected before the full checks.
    - Edit transport: `cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && "$PYTHON" -s -P -` for Python stdin edits, or the noted `cat > <allowed-file>` heredocs. No saved helper script or extra repository file was created.

```bash
cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && ruff check pipeline/data/scenarios.py pipeline/data/catalog.py tests/test_data_scenarios.py tests/test_data_catalog.py tests/test_data_config.py
cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && ruff check pipeline/data/scenarios.py pipeline/data/catalog.py tests/test_data_scenarios.py tests/test_data_catalog.py tests/test_data_config.py && "$PYTHON" -s -P -m pytest tests/test_data_scenarios.py tests/test_data_catalog.py tests/test_data_config.py
cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && awk "length(\$0)>88 {print FILENAME, FNR, length(\$0)}" pipeline/data/scenarios.py pipeline/data/catalog.py tests/test_data_scenarios.py tests/test_data_catalog.py tests/test_data_config.py
cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && ruff check pipeline tests
cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && "$PYTHON" -s -P -m pytest
cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && ruff check pipeline tests && git status --short --ignored && git add pipeline/data/scenarios.py pipeline/data/catalog.py tests/test_data_scenarios.py tests/test_data_catalog.py tests/test_data_config.py && git commit -m "Verify public catalogues and define fixed scenarios"
```

    Result: Ruff PASS; full suite 26 passed.

  - Step 5.4: Python stdin edits; 3 targeted tests passed, then two long test lines wrapped.
    - Edit transport: `cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && "$PYTHON" -s -P -` for Python stdin edits, or the noted `cat > <allowed-file>` heredocs. No saved helper script or extra repository file was created.

```bash
cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && ruff check pipeline/data/labels.py tests/test_data_labels.py && "$PYTHON" -s -P -m pytest tests/test_data_labels.py && awk "length(\$0)>88 {print FILENAME, FNR, length(\$0)}" pipeline/data/labels.py tests/test_data_labels.py
cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && ruff check pipeline tests
cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && "$PYTHON" -s -P -m pytest
cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && git status --short --ignored && git add pipeline/data/labels.py tests/test_data_labels.py && git commit -m "Select supplied spectroscopic and many-band labels"
```

    Result: Ruff PASS; full suite 29 passed.

  - Step 5.5: cat heredocs for both files, followed by Python stdin line wrapping and class blank-line indentation; each targeted test run passed all 15 tests.
    - Edit transport: `cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && "$PYTHON" -s -P -` for Python stdin edits, or the noted `cat > <allowed-file>` heredocs. No saved helper script or extra repository file was created.

```bash
cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && ruff check pipeline/data/folds.py tests/test_data_folds.py && "$PYTHON" -s -P -m pytest tests/test_data_folds.py
cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && ruff check pipeline/data/folds.py tests/test_data_folds.py && "$PYTHON" -s -P -m pytest tests/test_data_folds.py
cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && ruff check pipeline tests
cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && "$PYTHON" -s -P -m pytest
cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && git status --short --ignored && git add pipeline/data/folds.py tests/test_data_folds.py && git commit -m "Reproduce fixed folds and verify immutable run products"
```

    Result: Ruff PASS; full suite 44 passed.

  - Step 5.6: Python stdin edits; 6 targeted tests passed, then two long lines wrapped.
    - Edit transport: `cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && "$PYTHON" -s -P -` for Python stdin edits, or the noted `cat > <allowed-file>` heredocs. No saved helper script or extra repository file was created.

```bash
cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && ruff check pipeline/data/features.py tests/test_data_features.py && "$PYTHON" -s -P -m pytest tests/test_data_features.py && awk "length(\$0)>88 {print FILENAME, FNR, length(\$0)}" pipeline/data/features.py tests/test_data_features.py
cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && ruff check pipeline tests
cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && "$PYTHON" -s -P -m pytest
cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && git status --short --ignored && git add pipeline/data/features.py tests/test_data_features.py && git commit -m "Build shared filled photometry and SOM features"
```

    Result: Ruff PASS; full suite 50 passed.

  - Step 5.7: prefixed cat heredocs for each file; 9 targeted tests passed; Python stdin line-length audit passed.
    - Edit transport: `cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && "$PYTHON" -s -P -` for Python stdin edits, or the noted `cat > <allowed-file>` heredocs. No saved helper script or extra repository file was created.

```bash
cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && ruff check pipeline/data/truth.py tests/test_data_truth.py
cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && "$PYTHON" -s -P -m pytest tests/test_data_truth.py
cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && ruff check pipeline tests
cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && "$PYTHON" -s -P -m pytest
cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && git status --short --ignored && git add pipeline/data/truth.py tests/test_data_truth.py && git commit -m "Write and verify harness-layout validation catalogues"
```

    Result: Ruff PASS; full suite 59 passed.

  - Step 5.8: Python stdin edit added the two CLI dirty-refusal cases and wrapped four records-test lines; Python stdin AST/line-length audit returned Style audit PASS.
    - Edit transport: `cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && "$PYTHON" -s -P -` for Python stdin edits, or the noted `cat > <allowed-file>` heredocs. No saved helper script or extra repository file was created.

```bash
cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && ruff check pipeline tests
cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && "$PYTHON" -s -P -m pytest
cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && git status --short --ignored && git add tests/test_records.py && git commit -m "Check both data writers refuse dirty source trees"
```

    Result: Ruff PASS; full suite 61 passed.

  - Independent read-only card/config comparison returned `card/config: 16 16 18 []`: every count, hash, feature table and limit value matched the card.
  - Before rehearsal: `git status --short --ignored` plus a prefixed Python stdin preflight checked `git status --short`, `records.git_describe(paths.code())`, all four real data/record run folders, and the new scratch folder. Immediately before real runs, a second preflight rechecked the clean tree and all four real targets. Both preflights passed; the real targets were absent.
  - Step 5.9, scratch `rehearsal-1`, in this order:

```bash
cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && PZDC_OUTPUT=/pscratch/sd/y/yhzhang/DESC-PZDC/work/c01_data_layer/rehearsal-1 "$PYTHON" -s -P -m pipeline.data.folds --run 20261031-01; echo "exit $?"
cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && PZDC_OUTPUT=/pscratch/sd/y/yhzhang/DESC-PZDC/work/c01_data_layer/rehearsal-1 "$PYTHON" -s -P -m pipeline.data.folds --verify 20261031-01; echo "exit $?"
cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && PZDC_OUTPUT=/pscratch/sd/y/yhzhang/DESC-PZDC/work/c01_data_layer/rehearsal-1 "$PYTHON" -s -P -m pipeline.data.truth --folds-run 20261031-01 --run 20261031-01; echo "exit $?"
cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && PZDC_OUTPUT=/pscratch/sd/y/yhzhang/DESC-PZDC/work/c01_data_layer/rehearsal-1 "$PYTHON" -s -P -m pipeline.data.truth --verify 20261031-01; echo "exit $?"
```

    All four commands printed `exit 0`; each verifier printed `PASS`. All 16 scenario reproduction checks passed. Rehearsal-2 and rehearsal-3 were unused.
  - Step 5.10, real runs once each, in this order; the second started only after the first printed `exit 0`:

```bash
cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && "$PYTHON" -s -P -m pipeline.data.folds --run 20261031-01; echo "exit $?"
cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && "$PYTHON" -s -P -m pipeline.data.truth --folds-run 20261031-01 --run 20261031-01; echo "exit $?"
```

    Both printed 16 scenario PASS lines and `exit 0`. No tracked file was edited between or during these runs.
  - Step 5.11 / section 6, final acceptance commands below, in listed launch order (independent read-only checks were batched):

```bash
cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && ruff check pipeline tests
```

    PASS: All checks passed!

```bash
cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && "$PYTHON" -s -P -m pytest
```

    PASS: 61 passed in 44.67s.

```bash
cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && git status --short --ignored
```

    PASS: only !! .ruff_cache/, pipeline/__pycache__/, pipeline/data/__pycache__/, tests/__pycache__/; no uncommitted files.

```bash
cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && "$PYTHON" -s -P -m pipeline.data.folds --verify 20261031-01; echo "exit $?"
```

    PASS; exit 0.

```bash
cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && sha256sum "$PZDC_OUTPUT/data/folds/20261031-01/summary.json"
```

    PASS: 933302eb51d261a68805d68acc4b7bf1f5ce4abfffdfe307066696ce0893e63e.

```bash
cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && cd "$PZDC_OUTPUT/data/folds/20261031-01" && LC_ALL=C ls taskset_*.hdf5 | xargs sha256sum | sha256sum
```

    PASS: 0aa4d04f27d80fa25e7e6b37e9f214e98648e0f7add8318c9cc927cc29cadba2.

```bash
cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && "$PYTHON" -s -P -c "import json, sys; c = json.load(open(sys.argv[1])); s = [x[\"checks\"] for x in c[\"scenarios\"].values()]; print(c[\"passed\"], c[\"exact_equivalence\"], sum(x[\"duplicate_exact_equal\"] for x in s), sum(x[\"groups_exact_equal\"] for x in s), sum(v for x in s for k, v in x.items() if k.startswith(\"features_\")))" "$PZDC_OUTPUT/data/folds/20261031-01/checks.json"
```

    PASS: True True 16 16 18.

```bash
cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && "$PYTHON" -s -P -m pipeline.data.truth --verify 20261031-01; echo "exit $?"
```

    PASS; exit 0.

```bash
cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && "$PYTHON" -s -P -c "import json, sys; s = json.load(open(sys.argv[1])); print(len(s), sum(v[\"n_rows\"] for v in s.values()))" "$PZDC_OUTPUT/data/evaluation/20261031-01/summary.json"
```

    PASS: 16 198600.

```bash
cd /pscratch/sd/y/yhzhang/DESC-PZDC/cards/c01_data_layer && . ./ENV.sh && "$PYTHON" -s -P -c "import json, sys; [print(r[\"stage\"], r[\"git\"].endswith(\"-dirty\"), len(r[\"inputs\"]), len(r[\"outputs\"]), len(r[\"environment\"])) for r in (json.load(open(p)) for p in sys.argv[1:])]" "$PZDC_OUTPUT/records/folds/20261031-01/record.json" "$PZDC_OUTPUT/records/evaluation/20261031-01/record.json"
```

    PASS: folds False 34 18 5; evaluation False 51 33 5.

- **Results:** every section 6 acceptance check passed. Products are the 16 fold files plus two JSON files, and 16 validation input/truth pairs plus their JSON summary. Both real records are clean and contain the required input/output/environment counts. No metrics, plots or holdout evaluation were produced; fold 2 was only assigned, counted and hashed as the card permits. Login-node work only, 0 node-hours; no Slurm jobs.
  - Real fold record: `/global/cfs/cdirs/lsst/groups/MCP/CosmoCloud/DESC-PZDC/output/records/folds/20261031-01/record.json`.
  - Real validation record: `/global/cfs/cdirs/lsst/groups/MCP/CosmoCloud/DESC-PZDC/output/records/evaluation/20261031-01/record.json`.
  - Rehearsal records: `/pscratch/sd/y/yhzhang/DESC-PZDC/work/c01_data_layer/rehearsal-1/records/folds/20261031-01/record.json` and `/pscratch/sd/y/yhzhang/DESC-PZDC/work/c01_data_layer/rehearsal-1/records/evaluation/20261031-01/record.json`.
- **Deviations from the card, and why:** the initial card-prefix attempt could not cd because the worktree did not yet exist. The required development instructions/card were read for bootstrap, then the exact section 1 worktree creation command was used and all later remote scripts used the required card prefix. The first local sandbox SSH attempt could not reach the host; the authorized SSH retry succeeded. Perlmutter lacked the optional shell search executable `rg`, so Git file inventory/search was used instead; no RAILConda package was missing. A synthetic-test newline transcription and style issues were fixed before commits. No expected value or fixed algorithm was changed; no reproduction run failed; nothing was pushed or deleted.
- **Open questions for review:** none for c01. The cross-card comparison of c02 runtime features remains the merge-review action stated in section 5.1.
