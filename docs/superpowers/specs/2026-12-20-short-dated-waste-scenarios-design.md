# Short-dated supply scenarios for the simulator: design

Status: approved by the user in conversation, 2026-12-20.

## Intent and why

Simulated waste is identical across arms (about $120,989), all of it from stock
already on the shelf at the start. Orders placed during a run draw shelf lives
from each pair's observed receipts (mostly a year or more) and never expire. So
the simulator cannot say whether a better forecaster, or the policy's expiry cap,
reduces waste. This adds scenarios in which ordered stock can expire.

## Goals

- Waste differs across arms under stress, so forecaster and expiry-cap effects
  on waste become measurable, with paired bootstrap intervals.
- The default run (no scenario) is unchanged, byte for byte.
- Every arm faces the same short-dated lots (common random numbers).

## Non-goals / anti-goals

- Not a demand-collapse scenario (separate, later pass).
- No tuning of the model on the scenario results.
- Must not present severe-stress numbers as expected real-world waste.

## Constraints

- Synthetic data only; one world at a time on disk (disk space); long jobs run
  detached; ask before any commit or push.
- Data fact: receipts have median shelf life 638 days, 5% under 46 days,
  minimum 21; Antibiotics and Diabetes pairs have median 40 to 55 days in places.
  Practice figures (3 to 6 month short-dated lots) are general knowledge, not
  measured, and are labelled so in the docs.

## Approaches considered

1. **Per-order shelf-life override in the simulator (chosen).** A scenario
   modifies the pre-drawn `dating` array in `_build_world`, so all arms get
   identical lots. Small change, reuses everything.
2. Edit the generator's data to contain short-dated receipts. Rejected: changes
   the world and the starting state for every arm; large regeneration.
3. Per-arm random short-dating at order time. Rejected: arms would face
   different lots, breaking common random numbers.

## Design

- `--scenario NAME` option on `python -m pharmacy_inventory.simulate`; default
  `none`. Scenarios, defined in config or simulate.py:
  - `short_mix25` (headline): each order has a 25% chance of being short-dated,
    with 60 to 120 days of shelf life drawn uniformly; the rest keep their draw.
  - `short_mix10`, `short_mix50`: same with 10% and 50%.
  - `short_cap60` (severe stress): every order's shelf life capped at 60 days.
- Applied only to orders placed in the run, not to the starting stock or
  in-transit orders. Draws come from the world's seeded generator, identical
  across arms.
- Arms compared: `glm_fast_new`, `glm_new_no_expiry`, `glm_v1_new`, `legacy`,
  `flat28_new`.
- Outputs go to `outputs/simulation/<scenario>/`: summary, paired differences
  with bootstrap intervals (waste units and value, stock-out days, stock held),
  by-cause waste.
- Docs: a section in `docs/simulation.md` (waste no longer "untestable" for these
  scenarios, still synthetic), plus README pointer; real-world short-dating
  figures marked as general knowledge.
- Unit test: scenario modifies shelf lives as specified, leaves `none` unchanged,
  is identical across arms for a seed, and short lots appear at the stated rate.

## Left to the builder

Exact config names; how to share the summarising code with `analyze_simulation.py`;
whether scenario runs reuse the evaluation dispersion file (they should).

## Revision 2026-12-20: result of the short-dating run, and the demand-collapse scenario

The `short_mix25` run changed nothing: waste identical ($120,989, 16,315 units for
`glm_fast_new`), because median stock cover is 7.6 days (p90 18), so lots with 60 to
120 days of shelf life are sold before they expire. The short-dating scenarios stay
in the code (tested) but are a measured null result; `short_cap60`, `short_mix10`
and `short_mix50` were not run. The user chose the demand-collapse scenario next.

Demand-collapse design (approved by the user's instruction, details are my calls):
- `collapse_80` (headline) and `collapse_50`: from `SIM_COLLAPSE_START` (2025-05-01)
  demand of a seeded 20% of pairs (16 of 78, same pairs for every arm) falls
  permanently to 20% (or 50%) of the generator's realised demand, rounded to whole
  units. Starting stock and in-transit orders are untouched.
- Applied to the simulator's demand path only. Forecasters see it through their own
  simulated sales, so each arm must detect it itself.
- Same arms. Run `collapse_80` first; run `collapse_50` only if it is informative.
- Success: waste value differs across arms, with paired bootstrap intervals; the
  claims in the docs follow what is measured, including a null result if that is
  what happens.
