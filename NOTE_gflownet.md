# Experiment note: GFlowNet training (tried, not kept)

Run December 25-26, 2026, on base commit `e5f7b47`. The code was removed afterwards and never committed; this note, the tables
and the plot are what remains.

**Outcome.** GFlowNet training did not beat GRPO + tuned KL across the board. It won clearly on queens, tied the existing bonuses on latin,
traded pass@1 for coverage on StS and lost on both axes on graph paths. On graph and StS no setting came within 2 points of
GRPO's pass@1 on val, which is this project's bar for a usable setting.

## What was tried

Train the policy to *sample* token strings in proportion to a reward R(x) instead of maximizing it, with p0 the frozen SFT base:

- wrong x: R(x) = p0(x)
- correct x: R(x) = e^β · p0(x)^α

α = 1 targets the base conditioned on being right, the same optimum as RL with a full KL-to-base penalty of 1/β. α = 0 targets
uniform over correct token *strings*, so every spelling of a solution counts, not every solution. Each state has one parent, so P_B = 1 and
the balance condition is log Z(prompt) + log p(x) = log R(x).

- **Losses:** `vargrad` (variance within a prompt's group of log p(x) − log R(x); nothing to learn), `tb` (learned log Z), `subtb`
  (learned flow at every state, λ = 0.9). The flow head was log p0(prefix) + a zero-initialized MLP on the detached hidden state, lr 3e-3.
- **Off-policy data:** replay of up to 4 stored distinct correct answers per prompt; optionally half of each group sampled at temperature 1.5.
- **Settings (15):** `vargrad` at α ∈ {1, 0.5, 0} × β ∈ {2, 4, 8}; `tb`, `subtb`, replay, and replay + temperature at α 0.5, β 4; replay at α 0,
  β ∈ {4, 8}.
- **Runs:** 4 core bases × 15 settings × 3 RL seeds = 180, no failures. Same flags and eval splits as the `mem2_kl_<base>` sweeps, so the
  GRPO + KL curves in `results/mem/` are the comparison.

On-policy `vargrad` is close to what we already had: its gradient is REINFORCE on log R − log p with a group baseline, i.e. GRPO + KL
without the advantage normalization. The new parts are α < 1 and learning from replay without importance weights.

## Results

![Coverage vs pass@1](results/gfn/frontier.png)

Held-out pass@1 / coverage, mean of 3 seeds. The GFlowNet setting is picked on val by the KL rule.

| base | GRPO | GRPO + tuned KL | GFlowNet, picked on val | unlikeliness + tuned KL |
|---|---|---|---|---|
| queens_p23 | 0.351 / 0.264 | 0.331 / 0.634 | **0.365 / 0.790** (α 0, β 4, replay) | 0.343 / 0.709 |
| latin_p60 | 0.710 / 0.703 | 0.698 / 0.982 | 0.705 / 0.989 (α 0, β 8, replay) | 0.690 / 0.996 |
| sts_mid | 0.597 / 0.674 | 0.564 / 0.792 | 0.540 / 0.874 (α 0.5, β 8) † | 0.541 / 0.856 |
| graph_s24000 | 0.604 / 0.698 | same (KL 0) | 0.490 / 0.660 (α 0, β 8, replay) † | 0.598 / 0.757 |

† No setting within 2 points of GRPO's val pass@1; the one with the highest val pass@1 is shown.

Every setting: [results/gfn/REPORT_data.md](results/gfn/REPORT_data.md). The val pick against every bonus:
[results/gfn/PICK.md](results/gfn/PICK.md).

- **graph_s24000: fails.** The best held-out pass@1 of any setting is 0.490 against GRPO's 0.604. pass@1 rises with β up to 8, the largest tried,
  so the policy may still be under-trained or under-rewarded there; higher β and longer runs were not tested.
- **sts_mid: a trade, not a win.** Replay with α 0, β 8 is +0.039 ± 0.005 coverage above the KL curve at matched pass@1, but short of GRPO's
  pass@1. The val pick is level with unlikeliness.
- **latin_p60: no room.** Coverage is near its ceiling for every method.
- **queens_p23: the one real gain.** Coverage +0.155 ± 0.014 and pass@1 +0.034 ± 0.017 over GRPO + tuned KL; no bonus reaches that coverage.

## Lessons

- Dropping the base prior helped: at every β, α = 0 had at least the pass@1 of α = 1 on every base.
- Replay was the useful ingredient on queens: at α 0, β 4 it moved coverage from 0.654 to 0.790 at the same pass@1.
- SubTB at λ = 0.9 barely moved the policy off the base. TB with a learned log Z was no better than `vargrad`. Neither got its own tuning.

## Caveats

- The queens pool repeats each prompt about 9 times, which favors replay. Whether the gain survives with fewer repeats is **untested**.
- GFlowNet was picked from 15 settings while each bonus ran at one fixed weight, which favors GFlowNet.
- 3 RL seeds per setting.

## If someone picks this up again

Start from replay with α = 0, and first test whether the queens gain needs repeated prompts. `progsyn_p32_4.8m` suits this: it has GRPO
references at 1,074 and 8,000 prompts and room in coverage. If the gain survives, try β > 8 on graph paths. Replay on top of GRPO + KL would
show whether replay alone explains the gain.
