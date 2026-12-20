# Short-dated supply scenarios Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let the simulator run scenarios in which orders placed during the run can arrive short-dated, so waste differs across arms and can be measured.

**Architecture:** A scenario post-processes the pre-drawn per-day shelf-life array in `_build_world` using its own RNG stream, so the default run and the main RNG stream are untouched and every arm sees identical lots. The CLI gains `--scenario`; scenario outputs go to `outputs/simulation/<scenario>/`; `analyze_simulation.py` reads from there.

**Tech Stack:** Python, numpy, pandas, pytest (venv3, see memory notes).

**Spec:** `docs/superpowers/specs/2026-12-20-short-dated-waste-scenarios-design.md`

## Global Constraints

- Default run (`--scenario none`) must be byte-identical to today's output.
- Scenarios affect only orders placed in the run (the `draws[key]["dating"]` array), never starting stock or in-transit orders.
- Scenarios: `short_mix10`, `short_mix25` (headline), `short_mix50` (share of orders short-dated; shelf life uniform 60 to 120 days), `short_cap60` (every order capped at 60 days).
- Arms: `glm_fast_new`, `glm_new_no_expiry`, `glm_v1_new`, `legacy`, `flat28_new`.
- Do not tune any model on the results. Ask the user before every commit or push. One generated world on disk; long jobs detached; check `Get-PSDrive C` first.
- Real-world short-dating figures in docs are general knowledge, labelled as such.

## Review Focus

- A lot whose natural shelf life is already shorter than the scenario's draw is never lengthened (use the minimum). Test in Task 1.
- Different arms get identical lots for the same seed. Test in Task 1.
- Unknown scenario name fails loudly, not silently running the default. Test in Task 2.
- `none` leaves the dating array and the main RNG stream untouched. Test in Task 1.
- Scenario output must not overwrite or mix with the default `outputs/simulation/daily_*.csv`. Test in Task 2.

---

### Task 1: Scenario function and world wiring

**Files:**
- Modify: `pharmacy_inventory/simulate.py` (`_build_world`, `simulate`)
- Test: `tests/test_simulate.py`

**Interfaces:**
- Produces: `SCENARIOS: dict[str, tuple[float, int, int] | None]` mapping name to `(share, lo_days, hi_days)` (`none` maps to `None`); `apply_scenario(dating: np.ndarray, name: str, rng: np.random.Generator) -> np.ndarray`; `_build_world(ds, seed, scenario="none")`; `simulate(ds, truth, panel, arm, seed=None, log=None, scenario="none")`.

- [ ] **Step 1: Write failing tests** in `tests/test_simulate.py` (fast, no dataset):
  - `test_none_returns_input_unchanged_and_draws_nothing`: `apply_scenario(a, "none", rng)` returns equal array and `rng` state unchanged.
  - `test_cap60_caps_every_lot_and_never_lengthens`: input `[30, 59, 60, 400, 900]` gives `[30, 59, 60, 60, 60]`.
  - `test_mix_short_dates_about_the_stated_share`: 20,000 draws of 700 with `short_mix25`: share below 700 within 0.25 ± 0.02; all changed values in `[60, 120]`; unchanged values equal 700.
  - `test_mix_never_lengthens_naturally_short_lots`: input all 40 with `short_mix50` gives all 40.
  - `test_unknown_scenario_raises`: `pytest.raises(ValueError)`.
  - `test_same_seed_same_lots_for_any_arm` (`@pytest.mark.slow`, real dataset like the existing slow test): two `_build_world(ds, seed, "short_mix25")` calls return equal `dating` arrays; `_build_world(ds, seed, "none")` dating equals `_build_world(ds, seed)` dating; starting `batches` and `pipeline` identical between `none` and `short_mix25`.
- [ ] **Step 2: Run to verify they fail:** `venv3\Scripts\python.exe -B -m pytest tests/test_simulate.py -q -p no:cacheprovider -k "scenario or cap60 or mix"`. Expected: FAIL (names undefined).
- [ ] **Step 3: Implement `apply_scenario`** in `simulate.py`: `none` returns the input; otherwise for each element, short-dated with probability `share` (one `rng.random(len)` draw), replacement value `rng.integers(lo, hi + 1, len)`, result `np.where(short, np.minimum(dating, replacement), dating)`. Unknown name raises `ValueError`.
- [ ] **Step 4: Wire into `_build_world`:** add the `scenario` parameter; after the existing `rng.choice(dating, ...)` line, call `apply_scenario` with a separate generator `np.random.default_rng([seed, i, 7])` so the main stream is unchanged. Thread `scenario` through `simulate`.
- [ ] **Step 5: Run tests** (command as Step 2, then the full file). Expected: PASS.
- [ ] **Step 6: Commit** (ask the user first): `git add tests/test_simulate.py pharmacy_inventory/simulate.py`.

### Task 2: CLI option and scenario output folder

**Files:**
- Modify: `pharmacy_inventory/simulate.py` (`_run_arm`, `main`)
- Test: `tests/test_simulate.py`

**Interfaces:**
- Consumes: `SCENARIOS`, `simulate(..., scenario=)` from Task 1.
- Produces: `output_dir(scenario: str) -> Path` returning `config.OUTPUT_DIR / "simulation"` for `none` and `.../simulation/<scenario>` otherwise; CLI `--scenario` (choices `list(SCENARIOS)`, default `none`); `_run_arm((name, scenario))` writes `daily_<name>.csv` into `output_dir(scenario)`.

- [ ] **Step 1: Write failing tests:** `test_output_dir_none_is_default_folder`, `test_output_dir_for_scenario_is_subfolder` (path ends with `simulation/short_mix25`), `test_cli_rejects_unknown_scenario` (`pytest.raises(SystemExit)` on `main(["--scenario", "bogus"])`).
- [ ] **Step 2: Run to verify fail.**
- [ ] **Step 3: Implement** `output_dir`, change `_run_arm` to take a `(name, scenario)` tuple (needed for `ProcessPoolExecutor.map`), create the folder, add the `--scenario` argument and pass it through both the parallel and serial paths.
- [ ] **Step 4: Run tests.** Expected: PASS.
- [ ] **Step 5: Commit** (ask the user first).

### Task 3: Analysis for a scenario folder

**Files:**
- Modify: `experiments/analyze_simulation.py`

**Interfaces:**
- Consumes: `simulate.output_dir`.
- Produces: `python experiments/analyze_simulation.py BASE_ARM [SCENARIO]` reads and writes `summary.csv`, `differences_vs_<BASE>.csv` and the text log in `output_dir(SCENARIO)`; with no scenario it behaves exactly as today.

- [ ] **Step 1:** Replace the fixed `OUT` with `S.output_dir(sys.argv[2] if len(sys.argv) > 2 else "none")`. The existing `arms["legacy"]` reference requires the `legacy` arm in every scenario run (it is in the arm list).
- [ ] **Step 2: Verify default unchanged:** run `python experiments/analyze_simulation.py glm_new` and confirm `git diff --stat outputs/simulation` shows no changes to committed files.
- [ ] **Step 3: Commit** (ask the user first).

### Task 4: Run the scenarios and write up

**Files:**
- Create: `outputs/simulation/<scenario>/*` for each scenario
- Modify: `docs/simulation.md` (new section; edit the "Waste could not be compared" bullet to point to it), `README.md` (pointer, and the "waste not testable" row), `docs/model-versions.md` (waste caveat)

- [ ] **Step 1:** Check disk (`Get-PSDrive C`, at least 2 GB free). For each scenario in `short_mix25`, `short_mix10`, `short_mix50`, `short_cap60`, run detached: `python -m pharmacy_inventory.simulate --scenario S --arms glm_fast_new glm_new_no_expiry glm_v1_new legacy flat28_new --jobs 3`, then `python experiments/analyze_simulation.py glm_fast_new S`. Poll in loops under 10 minutes. Expected per scenario: five `daily_*.csv` files and a summary where waste differs between arms.
- [ ] **Step 2: Sanity check:** in `short_cap60` and `short_mix25`, waste is above the default run's $120,989 for at least one arm; if waste is identical across arms in all scenarios, stop and report to the user instead of writing it up.
- [ ] **Step 3: Docs.** A "Short-dated supply" section in `docs/simulation.md` with: scenario definitions, a per-scenario table (waste value, stock-out days, stock held per arm, paired differences with 95% intervals versus `glm_fast_new`), a sensitivity line across 10/25/50%, and the labelled real-world note (data: median 638 days, 5% under 46; practice figures are general knowledge, not measured). State plainly which finding is clear, which is not, and that the severe cap is a stress test and not an expectation.
- [ ] **Step 4: Verify** the numbers in the doc against the CSVs, then run the full test suite (about 90 s). Expected: all pass.
- [ ] **Step 5: Commit and push** only after the user approves.
