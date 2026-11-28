# DECOMPOSITION — the task in named parts, before any code

**The task:** given the shop, obtain an ordering policy by each of three routes (order-up-to sweep,
value iteration, Q-learning), score all three by one rule, see what changes when one condition of the
shop changes, and recommend one route in writing.

Notation used below: `S = capacity + 1 = 11` stock levels (states `0..10`), `A = 11` order sizes
(actions `0..10`), an order `a` at stock `s` is *legal* when `s + a <= capacity`. γ = 0.95 throughout.

## 1. The subproblems

The task splits into eight subproblems. S1 is the common ground, S2–S4 are the three routes (one per
route, nothing else), S5–S7 are the three experiments, S8 turns the numbers into a decision.

| # | Subproblem | What it does (one or two sentences) | Written by |
|---|---|---|---|
| S1 | **Shop and scoring rule** | Defines the shop (prices, demand, capacity, optional delivery fee `K`), the legal orders, the transition table `P`, `R`, and the *one* rule every policy is scored by: exact expected discounted return from stock 5 in an endless shop. | supplied |
| S2 | **Route A: order-up-to sweep** | Simulates every "top the shelf up to `L`" rule for a number of 100-day episodes, keeps the level with the best mean simulated return. Uses the simulator only. | supplied |
| S3 | **Route B: value iteration** | From `P` and `R`, repeats the Bellman optimality backup until `V` stops moving and returns the greedy policy. Two parts: the backup `V → Q` (mine) and the repeat/stop loop (supplied). | backup: me |
| S4 | **Route C: Q-learning** | Lives in the simulated shop one day at a time, chooses orders ε-greedily and updates one `Q(s,a)` per day from the observed reward and next stock; never sees `P` or `R`. Two parts: the choice and the update (mine), the day loop and step-size schedule (supplied). | choice + update: me |
| S5 | **Fair comparison on the lecture shop** | Runs S2, S3, S4 on the same shop, γ, scoring rule and the same ten seeds; reports score, spread across seeds, regret against the optimum, and cost (days, backups, seconds). | supplied harness, run by me |
| S6 | **Change one condition (delivery fee)** | Measures, for a range of fees, how far the best order-up-to rule is from the optimum; I pick one fee `K > 0` and repeat S5 on that shop. | choice of `K`: me |
| S7 | **Equal budget of days** | On the fee shop, gives Q-learning and the sweep the same number of days (1,000 … 100,000) and records regret per budget. | run by me |
| S8 | **Record and recommend** | Writes every measured number to `results.json`, then argues in `JUSTIFICATION.md` which route to use, for which manager, what would reverse the choice and what the comparison cannot settle. | me |

**Completeness check.** Walk the task sentence by sentence: *"obtain a policy by each of three
routes"* → S2, S3, S4; *"score all three by one rule"* → S1 (rule) + S5 (applied identically);
*"change one condition"* → S6; *"same number of days"* (from the assignment text) → S7;
*"recommend in writing"* → S8. Every phrase maps to at least one subproblem, so nothing is missing.

**No overlap.** Each subproblem owns one kind of output and nothing else produces it: only S1 defines
the shop and computes scores; only S2–S4 produce policies; only S5–S7 run experiments (they differ in
the *shop* or the *budget*, not in the code they call); only S8 writes conclusions. The routes never
score themselves — they hand a policy to S1's scoring rule. That is the boundary that makes the
comparison fair.

**Could the set be smaller?** S5 and S6 run the same comparison code, and could be merged into "run
the comparison on a list of shops". I keep them apart because S6 contains a *decision* (which `K`) that
must be justified from its own table (4a) before the comparison is rerun, and because the lecture shop
is the baseline the fee shop is read against. S3 and S4 could be merged into "learning routes", but
they need different inputs (a model vs. experience) and that difference is exactly what the
recommendation is about, so merging them would hide the thing being compared.

## 2. Inputs, outputs and data flow

| # | Inputs (name: type, shape) | Outputs (name: type, shape) | When the input is wrong / result unusable |
|---|---|---|---|
| S1 | `ShopParams` (capacity:int, price:int, unit_cost:int, holding/shortage cost:int, demand_probs: tuple of floats summing to 1, order_fixed_cost `K`:int ≥ 0); `gamma`: float in [0,1) | `p_next`: float `(A,S,S)`, `p_next[a,s,s']`; `reward`: float `(S,A)`; `mask`: bool `(S,A)`; `score_policy(policy) → float` (tenge) | Rejects negative costs, demand that does not sum to 1, start stock outside `0..capacity`, γ ≥ 1 (endless-shop value would diverge). |
| S2 | shop, γ, `n_episodes`: int, `seed`: int | `StrategyResult`: policy `(S,A)` (order-up-to `L`), score, env_steps = 11 · n_episodes · 100, backups = 0 | Can only return a legal policy by construction. If two levels are close, noisy episodes can pick the wrong one — visible as spread across seeds, not an error. |
| S3 | `p_next (A,S,S)`, `reward (S,A)`, `mask (S,A)`, `v (S,)`, γ | backup: `q (S,A)` with `q[s,a] = R[s,a] + γ Σ_{s'} P[a,s,s'] v[s']`; driver: greedy policy, score, number of sweeps, backups = sweeps · (legal pairs), env_steps = 0 | Driver raises if `q` has the wrong shape or a non-finite value on a legal pair, or if `V` has not settled within 10,000 sweeps (cannot happen for γ < 1: the backup is a γ-contraction). Illegal entries of `q` are ignored (masked). |
| S4 | choice: `q (S,A)` with −∞ on illegal pairs, `state`:int, `epsilon`:float, `mask (S,A)`, `rng`; update: `q`, `state`, `action`, `reward`:float, `next_state`:int, `alpha`:float, γ, `mask` | choice: a legal order `int`; update: changes `q[state, action]` in place, nothing else; driver: greedy policy over `q`, score, env_steps = backups = days | Choice must never return an illegal order (the environment raises if it does). Update must not touch any other entry. Pairs never visited stay at 0, so a too-small budget gives a poor but still legal policy — the regret shows it. |
| S5 | shop, γ, the three route functions, `q_steps`: int, `seeds`: tuple of ≥ 2 ints | `Comparison`: VI result (1 run), sweep and Q results (one per seed); table and `rows()` with score mean/sd/min/max, regret mean, env_steps, backups, sec/run | Refuses fewer than two seeds (no spread to report). |
| S6 | fee list (0…400), my `K`, S3, S5 | table: optimum, best order-up-to score and level, regret per fee; then a `Comparison` on `ShopParams(order_fixed_cost=K)` | `K ≤ 0` is flagged as missing by the last cell (it would just repeat S5). |
| S7 | `SHOP_K`, budgets (1,000 … 100,000 days), seeds, optimum from S6 | per budget: Q-learning regret mean/sd/max; sweep episodes, days actually used, regret mean/max | The sweep needs ≥ 2 episodes (2,200 days), so at small budgets it uses *more* days than the budget; the table reports the days actually used so the comparison is not silently unfair. |
| S8 | the printed tables of S5–S7 | `results.json`; `JUSTIFICATION.md` | Every number quoted must appear in the notebook output / `results.json`; a number that does not is a defect of S8. |

**Data flow (in execution order):**

1. S1 builds the shop → hands `p_next, reward, mask` to S3 and the simulator to S2 and S4.
2. S3 returns the **optimum** (score of the VI policy). No policy can score above it under S1's rule,
   so it is the reference that turns every other score into a **regret**.
3. S2 and S4 each return a policy → S1 scores it → regret = optimum − score.
4. S5 = steps 2–3 on the lecture shop, ten seeds.
5. S6 = steps 2–3 for several fees (VI vs. best order-up-to), then S5 again at my `K`.
6. S7 = S2 and S4 at the shop of S6 with equal budgets; uses the optimum of S6.
7. S8 reads S5, S6, S7 → `results.json` → `JUSTIFICATION.md`.

```
          ┌──────────── S1 shop + scoring rule ────────────┐
          │ P, R, mask        simulator        score_policy│
          ▼                     │  │                  ▲
   S3 value iteration           │  │                  │ policies
     (optimum) ─────┐           ▼  ▼                  │
                    │     S2 sweep   S4 Q-learning ───┘
                    ▼         │          │
            S5 compare (lecture shop, 10 seeds) ── S6 fee K ── S7 equal days
                                     │
                                     ▼
                     S8 results.json → JUSTIFICATION.md
```

**Implementable in isolation.** Each of my three functions is specified above by its signature,
shapes, formula and failure rules alone: the backup needs no knowledge of the driver except "return
`q (S,A)`"; the choice needs only "random legal order with probability ε, else the best legal one";
the update needs only the one-step Q-learning formula with the max over legal next orders.

## 3. Constraints, assumptions and the reason for the split

**Constraints, per subproblem.**

- *Held identical for all routes (S5–S7):* the shop, γ = 0.95, the scoring rule (S1, exact, no
  simulation noise), the ten seeds `0..9`. A route never scores itself.
- *S2* may use the simulator only, and only order-up-to rules (it cannot find a rule outside that family).
- *S3* may use `P` and `R` and no days of experience; it must stop on a tolerance (1e-6 tenge).
- *S4* may use days of experience only, never `P` or `R`; it must only choose legal orders; the
  episode cut at day 100 is truncation, so the last day's update still bootstraps from the next stock.
- *S6* changes exactly one condition (the delivery fee); everything else stays as in S5.
- *S7* gives both sample-based routes the same budget of days; where that is impossible (the sweep's
  minimum of 2,200 days), the extra is reported, not hidden.
- *S8* may quote only numbers the notebook printed, with shop, fee, seeds and days.

**Assumptions, and where each matters.**

| Assumption | Matters for |
|---|---|
| The demand distribution is fixed (stationary) and independent from day to day. | S1, S3 (the table is correct for every day), S4 (old days stay informative) |
| Zero lead time, lost sales, capacity 10 — as in the lecture shop. | S1; all routes inherit it |
| The transition table handed to value iteration is *exactly* the shop the others simulate. | S3, and through it the optimum used by every regret |
| γ = 0.95 and an endless shop represent the manager's objective. | S1 scoring, S8 |
| Ten seeds are enough to see the spread of one run. | S5–S7, S8 |
| Q-learning's defaults (α = 0.5 decaying with half-life 50, ε = 0.2) are reasonable, not tuned. | S4, S7 |

**Why this split.** The split is by *what each part is allowed to know*: S1 knows everything, S3 knows
the model, S2 and S4 know only the simulator, and S5–S8 know only results. This matches the question
the task asks ("which way of finding a policy should you trust, given what you know?"), keeps the
scoring rule outside every route so no route can be favoured, and puts each piece of code I write
(backup, choice, update) inside exactly one subproblem.

**Alternative split considered and rejected: by notebook part** (Part 1 shop, Part 2 routes, Part 3
lecture comparison, Part 4 fee, Part 5 results). I rejected it because its boundaries follow the
order of presentation, not the data: the same comparison would appear twice (Part 3 and 4b) as
different subproblems, value iteration and Q-learning would sit in one part although they need
different inputs, and the scoring rule would have no subproblem of its own — so nothing in the
decomposition would guarantee it is the same for all routes. I also considered splitting into just
"model-based" vs. "model-free", but the sweep is neither a learner nor model-based and would not fit.

**The assumption that would hurt most if wrong:** that the transition table used by value iteration
is the true shop. Every regret is measured against value iteration's optimum; if `P` were wrong (a
misestimated demand distribution), the "optimum" would be optimal for the wrong shop, all regrets
would be measured against the wrong reference, and the recommendation of the model-based route would
rest on a model a real manager does not have.
