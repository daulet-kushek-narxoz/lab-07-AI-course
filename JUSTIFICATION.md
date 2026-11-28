# JUSTIFICATION

All numbers here come from my run of `lab07_three_routes.ipynb` (saved with outputs) and are also in
`results.json`. If not said otherwise: gamma = 0.95, the score is the exact expected discounted return
from stock 5 in an endless shop (`score_policy`), seeds 0..9, Q-learning with the default settings
(alpha = 0.5 decaying as alpha / (1 + n/50), epsilon = 0.2, I did not change them), and the sweep uses
30 episodes of 100 days per level (33,000 days). "Lecture shop" means fee K = 0, "fee shop" means
K = 200 tenge.

## 1. What was held identical

What I wrote: three functions. `bellman_backup` computes the one-step lookahead
`Q = R + gamma * P * V`, in numpy `reward + gamma * (p_next @ v).T`. `epsilon_greedy` returns a random
legal order with probability epsilon, otherwise the legal order with the highest Q (ties go to the
smaller order). `q_update` does `Q(s,a) += alpha * (r + gamma * max over legal a' of Q(s',a') - Q(s,a))`,
and it always looks ahead from the next stock, because the cut at day 100 is truncation and not
termination. Everything else (the shop, the transition table, the drivers, the step size schedule, the
scoring and the comparison) is the supplied `lab07_core.py`, unchanged in the first cell.

Checks: both passed (cells 7 and 10, and again in the last cell): "check_bellman_backup: all three
tests passed" and "check_q_learning: all tests passed".

- `check_bellman_backup` tests the backup with v = 0 (must give R), with a constant v (must add
  `gamma * c`, which only works if the sum is over the next state), and with an uneven v at five
  (stock, order) pairs against an expectation computed straight from `day_outcome`.
- `check_q_learning` tests the choice with epsilon = 0 (greedy), epsilon = 1 (only legal orders, at
  least 5 different ones) and epsilon = 0.2 (greedy share 80 to 93 %), and the update on one example
  worked out by hand (10 goes to 18.7) and that no other entry changes.

What they don't test: the backup on a shop with a fee, what happens on illegal entries, the update at
the episode cut, and whether the learned policy is actually good. That last part is what the
comparison shows. One more check I did: my value iteration's optimum on the lecture shop (8,460.2) is
the same as the exact score of order-up-to-4 in Part 1 (8,460.2), the best level in that table.

Same for all three routes (cells 3, 12, 17): one `ShopParams` per comparison, one `GAMMA = 0.95`, one
scoring function `score_policy` that gets every policy (no route scores itself), and the same
`SEEDS = tuple(range(10))` for both routes that use randomness.

Not the same: what each route knows and how many days it gets. Value iteration uses the table and
0 days. The sweep uses 33,000 simulated days, Q-learning 100,000 (Parts 3 and 4b). In Part 4c both
sample-based routes get the same days, except at 1,000 and 3,000 days, where the sweep can't run fewer
than 2 episodes per level and used 2,200 days (more than Q-learning got at 1,000).

## 2. Why each route behaves as it does

Value iteration. The principle is that the Bellman optimality operator is a contraction with factor
gamma: every sweep `V <- max over a of (R + gamma * P * V)` makes the distance to the fixed point `V*`
at least 5 % smaller (gamma = 0.95). So I expected it to converge from any start to the exact optimum,
in about log(tol / |V|) / log(gamma) sweeps. With tol = 1e-6 tenge and V in the thousands that is a few
hundred sweeps. In my run it took 386 sweeps (25,476 backups) on the lecture shop and 24,882 backups on
the fee shop, 0.01 s per run, and it scores the optimum by definition (8,460.2 and 6,065.5). It also
shows what the best rule looks like: on the fee shop it is "order up to 6 when stock <= 2", an (s, S)
rule and not a plain order-up-to rule.
Where it stops working: it needs the exact P and R. If the demand distribution is wrong, it gives the
optimum for the wrong shop and nothing in the output tells you that. Each sweep costs
states x actions x next states, so with many products or a lead time (stock on the way becomes part of
the state) the table gets huge. And when gamma gets close to 1 the number of sweeps grows like
1 / (1 - gamma).

Order-up-to sweep. The principle is Monte Carlo averaging inside a limited family of policies. The
average of the simulated returns gets more accurate like 1 / sqrt(episodes), and it picks the best
level. So I expected: if the optimum is in the family, it finds it with enough episodes. If it is not,
there is a floor on the regret that more data can't remove.
On the lecture shop the optimum is order-up-to-4, and all 10 seeds picked level 4 (regret 0.0, sd 0.0).
On the fee shop the optimum is an (s, S) rule, which is not in the family. The sweep again picked
level 4 on every seed and its regret stays at 983.3 at both 30,000 and 100,000 days in Part 4c. That is
exactly the gap between the best order-up-to rule and the optimum in table 4a. With only 2 episodes
the noise comes on top of that (mean 1,004.2, max 1,192.5, so some seeds picked a worse level).
Where it stops working: whenever there is a fixed cost per order, so ordering a little every day is
wasteful. The bigger the fee, the bigger the floor (table 4a: 54.3 at K = 50, 352.1 at K = 100, 983.3
at K = 200, 2,864.5 at K = 400).

Q-learning. The principle is stochastic approximation of the same Bellman fixed point from samples.
Every day is one sample of the backup that value iteration computes as an expectation. If every
(state, order) pair is visited infinitely often (epsilon = 0.2 makes sure of that) and the step sizes
satisfy sum alpha = infinity and sum alpha^2 < infinity (alpha / (1 + n/50) decays like 1/n, so it
does), Q converges to `Q*` with probability 1. It is off-policy, so it learns the greedy policy while
acting epsilon-greedy. So I expected no floor (it can learn the (s, S) rule) but slow and noisy
learning, because one day updates only one of the 66 legal pairs and some pairs, like stock 9 order 1,
are rare.
In my run on the fee shop the regret mean (sd) was 641.8 (355.3) at 1,000 days, 351.4 (221.3) at 3,000,
204.6 (203.2) at 10,000, 46.2 (40.5) at 30,000 and 86.2 (108.2) at 100,000. The drop from 1,000 to
30,000 days is what the principle predicts. The rise from 30,000 to 100,000 doesn't contradict it:
it is smaller than the spread over seeds, and the score is for the greedy policy, which can flip when
two orders have almost the same Q value (a few tenge of difference in Q can change the policy). On the
lecture shop seed 0 found the exact optimum (regret 0.0), and the mean over 10 seeds was 39.2 (sd 41.5).
Where it stops working: the guarantee is only in the limit and says nothing about a fixed budget. With
a constant step size the guarantee is gone. If demand changes over time, old days mislead it. And for
big state spaces a Q table is not possible anymore, you need function approximation, which has no such
guarantee.

## 3. What was measured

Lecture shop (K = 0), 10 seeds, Part 3:

| route | days | backups | score mean | sd | min | max | regret mean | sec/run |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| order-up-to sweep | 33,000 | 0 | 8,460.2 | 0.0 | 8,460.2 | 8,460.2 | 0.0 | 0.36 |
| value iteration | 0 | 25,476 | 8,460.2 | - | - | - | 0.0 | 0.01 |
| Q-learning | 100,000 | 100,000 | 8,421.0 | 41.5 | 8,341.5 | 8,460.2 | 39.2 | 1.64 |

Fee shop (K = 200), 10 seeds, Part 4b:

| route | days | backups | score mean | sd | min | max | regret mean | sec/run |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| order-up-to sweep | 33,000 | 0 | 5,082.2 | 0.0 | 5,082.2 | 5,082.2 | 983.3 | 0.31 |
| value iteration | 0 | 24,882 | 6,065.5 | - | - | - | 0.0 | 0.01 |
| Q-learning | 100,000 | 100,000 | 5,979.3 | 108.2 | 5,691.6 | 6,044.3 | 86.2 | 1.59 |

Fee shop, same days, 10 seeds, Part 4c (regret in tenge):

| days | Q mean | Q sd | Q max | sweep days used | sweep mean | sweep max |
|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 641.8 | 355.3 | 1,424.8 | 2,200 | 1,004.2 | 1,192.5 |
| 3,000 | 351.4 | 221.3 | 747.6 | 2,200 | 1,004.2 | 1,192.5 |
| 10,000 | 204.6 | 203.2 | 687.3 | 9,900 | 1,004.2 | 1,192.5 |
| 30,000 | 46.2 | 40.5 | 135.5 | 29,700 | 983.3 | 983.3 |
| 100,000 | 86.2 | 108.2 | 373.9 | 99,000 | 983.3 | 983.3 |

Q-learning had a lower mean regret than the sweep at every budget, even at 1,000 days where the sweep
got 2,200. But in the worst seed Q-learning at 1,000 days (1,424.8) was worse than the sweep's worst
(1,192.5), so for one single run it is not safely better at that budget.

Reproducing: run the notebook top to bottom with `FIXED_COST = 200` and the default alpha,
alpha_half_life and epsilon. The score has no simulation noise and the randomness comes from seeded
`numpy.random.SeedSequence`, so all numbers come out the same (only the seconds will differ).

Why K = 200: in table 4a it is the first fee where the best order-up-to rule clearly loses, 983.3 tenge,
about a sixth of the optimum of 6,065.5, and the shop is still profitable for every route. It is also
exactly one unit's margin (500 - 300), which seems like a realistic delivery fee, and at this fee the
best rule clearly changes shape (order up to 6 when stock <= 2, instead of up to 4 when stock <= 3
without a fee). At K = 50 the best order-up-to rule loses only 54.3, which would be hard to tell apart
from a learner's noise between seeds. K = 400 (2,864.5) would show the same thing, just more extreme.

Why regret and the same seeds: with a fee the scores move down and could even go below zero, so a
percentage of the score doesn't mean anything. Regret (optimum minus score) is in tenge, is never
negative under this scoring rule, and reads directly as "money lost by using this route". Using the
same seeds means all routes see the same demand, so a difference between them is not just luck, and
the spread over the 10 seeds shows how much one run can be trusted.

## 4. The choice, and what would reverse it

I recommend value iteration for a shop manager who knows, or can estimate well, the daily demand
distribution, the prices and the delivery fee, so someone who has the transition table. For that
manager it is better on both things I measured: it is exact (regret 0.0 on both shops) and cheapest
(0 days of experience, 0.01 s). On the fee shop it beats the sweep by 983.3 tenge (and the sweep also
needed 33,000 simulated days), and Q-learning by 86.2 tenge on average (373.9 in the worst seed), and
Q-learning needed 100,000 days. It also tells the manager something the sweep can't: with a delivery
fee you should wait until the shelf is down to 2 and then fill it up to 6, so order less often and in
bigger amounts.

For this manager a day of experience is a real day in the shop. 100,000 days is about 274 years,
30,000 is about 82. The smallest Q-learning budget I ran, 1,000 days (almost 3 years), still had a mean
regret of 641.8 with sd 355.3. If the model is available, none of the sample-based routes is worth it.

When I would choose something else:

- No fee (or any shop where the best rule is order-up-to), not sure about the table, but there is a
  simulator: the sweep. On the lecture shop it got regret 0.0 on all 10 seeds with 33,000 simulated
  days in 0.36 s, and the answer ("keep the shelf at 4") is easy for a manager to use without a
  computer. But not when there is a fixed order cost: its floor was 983.3 at K = 200.
- No table and no simulator I trust, only real days: Q-learning is the only one of the three that works
  at all. It beat the sweep at every equal budget on the fee shop, but needs tens of thousands of days
  to get close (46.2 at 30,000). So it makes sense only when days are cheap, for example many identical
  shops sharing their experience, or a simulator you can sample from but can't write down as a table.
- A shop too big for a table (many products, lead times, more stock levels): value iteration becomes
  too slow and some approximate or sample-based method has to take over.
- Demand that changes over time: a fixed table gets out of date, while a learner that keeps updating
  can follow the change. I did not test this (see section 5).

## 5. What this comparison cannot settle

- Only one shop, 10 seeds and two fees. I compared all three routes only at K = 0 and K = 200 (plus the
  VI vs. order-up-to table for six fees). 10 seeds show the spread but don't pin down the mean well:
  Q-learning's 46.2 (sd 40.5) at 30,000 days and 86.2 (sd 108.2) at 100,000 can't be told apart, so I
  don't claim that more days made it worse. On the lecture shop, Q-learning's regret of 39.2 is only
  about one sd (41.5) above zero.
- I did not change the learner's settings. alpha = 0.5, half-life 50 and epsilon = 0.2 were the
  defaults and I tuned nothing. With other settings the ranking of Q-learning vs. the sweep at small
  budgets could change, and a tuned learner would get closer to value iteration. I also did not vary
  the sweep's 30 episodes.
- The score is for the final policy, not for the cost of learning. Q-learning's 100,000 days included
  20 % random orders, and in a real shop those days lose money. That loss is not in the regret. The
  sweep's days cost nothing only because they are simulated.
- The "optimum" assumes the table is correct. Everything is compared to value iteration on the same
  model the simulator uses. I did not test value iteration with a wrong demand distribution, and I did
  not test the obvious middle way for a manager without a table: estimate the 7 demand probabilities
  from a few hundred days and then run value iteration. My numbers can't rank that.
- What I would run next: more seeds (like 50) at 30,000 and 100,000 days to separate those two budgets;
  a few values of epsilon and the half-life; value iteration with a wrong demand distribution, scored
  on the real shop; and the "estimate, then plan" route at 1,000 to 3,000 days.

So the recommendation of value iteration is solid as long as the table is known. The ranking of the
sweep vs. Q-learning is solid at K = 200 (the floor of 983.3 is far outside any spread), but not on
the lecture shop, and the budget at which Q-learning becomes good enough is uncertain.

## 6. AI-use declaration

I used Claude Code (an AI assistant from Anthropic that runs in the terminal) in this assignment.

- Environment: it set up a local Python virtual environment with numpy and a Jupyter kernel, so I
  could run the notebook on my laptop instead of Colab.
- Understanding the task: I used it to go through the README and `lab07_core.py` and explain what each
  part of the lab wants.
- Texts: it helped me write `DECOMPOSITION.md` and this `JUSTIFICATION.md`. It made drafts from the
  task and from my notebook output, and I checked them against my results.
- Code and errors: it helped write and check the three functions (`bellman_backup`, `epsilon_greedy`,
  `q_update`) against the formulas in the notebook and the supplied checks, and fixed mistakes along
  the way (for example a markdown formatting error in the decomposition). It suggested K = 200 from
  table 4a and I agreed with the reasons.

All numbers in this document are taken from my own notebook output and `results.json`, not from the AI
or from the README's reference numbers. I went through the principles in section 2 (the Bellman
operator being a contraction, Monte Carlo averaging and the floor of a limited policy family, the
conditions for Q-learning to converge) so that I can explain them myself.
