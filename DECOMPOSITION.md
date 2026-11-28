# DECOMPOSITION

Task: for the shop, get an ordering policy in three ways (order-up-to sweep, value iteration,
Q-learning), score all three with one rule, change one condition of the shop (a delivery fee) and
compare again, then recommend one route in writing.

Notation: the shop holds at most 10 units, so there are S = 11 stock levels (0..10) and A = 11 order
sizes (0..10). An order a at stock s is legal if s + a <= 10. Discount factor gamma = 0.95 everywhere.

## 1. The subproblems

I split the task into 8 subproblems. S1 is the shop and the scoring rule that everything else uses.
S2, S3 and S4 are the three routes, one each. S5, S6 and S7 are the experiments. S8 is writing up.

| # | Subproblem | What it does | Who writes it |
|---|---|---|---|
| S1 | Shop and scoring rule | Defines the shop (prices, demand, capacity, delivery fee K), which orders are legal, the transition table P and rewards R, and the one scoring rule: exact expected discounted return from stock 5 in an endless shop. | supplied |
| S2 | Order-up-to sweep | Simulates every rule "fill the shelf up to L" for some 100-day episodes and keeps the level with the best average return. Uses only the simulator. | supplied |
| S3 | Value iteration | Uses P and R, repeats the Bellman optimality backup until V stops changing, returns the greedy policy. The backup V to Q is mine, the loop and stopping are supplied. | backup: me |
| S4 | Q-learning | Plays the simulated shop day by day, picks orders epsilon-greedy and updates one Q(s,a) per day from the reward and next stock. Never sees P or R. The choice and the update are mine, the day loop is supplied. | choice and update: me |
| S5 | Comparison on the lecture shop | Runs S2, S3, S4 on the same shop, same gamma, same scoring rule and same 10 seeds. Reports score, spread over seeds, regret and cost (days, backups, seconds). | supplied harness, I run it |
| S6 | Change one condition | For several fees, compares the best order-up-to rule with the optimum. I pick one fee K > 0 and run S5 again on that shop. | choice of K: me |
| S7 | Same number of days | On the fee shop, gives Q-learning and the sweep the same budget of days (1,000 to 100,000) and records regret for each budget. | I run it |
| S8 | Record and recommend | Saves the numbers to results.json and writes JUSTIFICATION.md: which route, for which manager, what would change the choice, what the comparison can't show. | me |

How I checked the set is complete: I went through the task sentence by sentence. "Get a policy in
three ways" is S2, S3, S4. "Score all three with one rule" is S1 (the rule) plus S5 (using it the same
way for all). "Change one condition" is S6. "Same number of days" is S7. "Recommend in writing" is S8.
Every part of the task has a subproblem.

Why there is no overlap: each subproblem makes one kind of output and nobody else makes it. Only S1
defines the shop and computes scores. Only S2 to S4 make policies. Only S5 to S7 run experiments (they
differ in which shop or which budget, not in the code). Only S8 writes conclusions. The routes never
score themselves, they give a policy to S1. That is what keeps the comparison fair.

Could it be smaller? S5 and S6 use the same comparison code, so I could merge them into "run the
comparison on a list of shops". I kept them apart because S6 has a decision in it (which K) that has
to be justified from its own table first, and the lecture shop is the baseline I read the fee shop
against. S3 and S4 could be one "learning" subproblem, but they need different inputs (a model vs.
experience) and that difference is the main thing the recommendation is about.

## 2. Inputs, outputs and data flow

| # | Inputs | Outputs | If the input is wrong or the result is unusable |
|---|---|---|---|
| S1 | ShopParams (capacity, price, unit_cost, holding and shortage cost, demand_probs summing to 1, order_fixed_cost K >= 0), gamma in [0, 1) | p_next float (A, S, S) with p_next[a, s, s2]; reward float (S, A); mask bool (S, A); score_policy(policy) returning tenge | Rejects negative costs, demand that doesn't sum to 1, start stock outside 0..10, gamma >= 1 (the endless sum would not be finite). |
| S2 | shop, gamma, n_episodes (int), seed (int) | StrategyResult: policy (S, A), score, `env_steps = 11 * n_episodes * 100`, backups = 0 | Always gives a legal policy. If two levels are close, noise can make it pick the wrong one. That shows up as spread over seeds, not as an error. |
| S3 | p_next (A, S, S), reward (S, A), mask (S, A), v (S,), gamma | backup: q (S, A) with `q[s, a] = R[s, a] + gamma * sum over s2 of P[a, s, s2] * v[s2]`. Driver: greedy policy, score, number of sweeps, backups, env_steps = 0 | Driver raises an error if q has the wrong shape, if q is not finite on a legal pair, or if V has not settled after 10,000 sweeps (should not happen for gamma < 1). Values on illegal pairs are ignored. |
| S4 | choice: q (S, A) with -inf on illegal pairs, state, epsilon, mask, rng. update: q, state, action, reward, next_state, alpha, gamma, mask | choice: one legal order (int). update: changes q[state, action] in place and nothing else. Driver: greedy policy, score, env_steps = backups = days | The choice must never return an illegal order (the environment raises). The update must not change other entries. Pairs never visited stay at 0, so a small budget gives a bad but legal policy, and the regret shows it. |
| S5 | shop, gamma, the three route functions, q_steps (int), seeds (at least 2) | Comparison: one VI result, one sweep and one Q result per seed; a table with score mean, sd, min, max, regret mean, env steps, backups, sec/run | Refuses fewer than 2 seeds, because then there is no spread. |
| S6 | list of fees (0 to 400), my K, S3, S5 | table: optimum, best order-up-to score and level, regret, for each fee. Then a Comparison on ShopParams(order_fixed_cost=K) | K <= 0 is reported as missing by the last cell (it would just repeat S5). |
| S7 | the fee shop, budgets 1,000 to 100,000 days, seeds, optimum from S6 | per budget: Q-learning regret mean, sd, max; sweep episodes, days actually used, regret mean, max | The sweep needs at least 2 episodes (2,200 days), so for small budgets it uses more days than allowed. The table prints the days it really used. |
| S8 | the tables from S5, S6, S7 | results.json, JUSTIFICATION.md | Any number I quote must be in the notebook output. If it isn't, that's a mistake in S8. |

Data flow, in the order things run:

1. S1 builds the shop. P, R and mask go to S3. The simulator goes to S2 and S4.
2. S3 gives the optimum (score of the VI policy). No policy can score higher under S1's rule, so this
   is the reference for regret.
3. S2 and S4 each give a policy. S1 scores it. Regret = optimum minus score.
4. S5 is steps 2 and 3 on the lecture shop with 10 seeds.
5. S6 is VI vs. best order-up-to for several fees, then S5 again at my K.
6. S7 runs S2 and S4 on the shop from S6 with equal budgets and uses the optimum from S6.
7. S8 takes the results of S5, S6 and S7, writes results.json, then JUSTIFICATION.md.

Each of my three functions can be written from its row above alone. The backup only needs to return
q of shape (S, A). The choice only needs "random legal order with probability epsilon, otherwise the
best legal one". The update only needs the Q-learning formula with the max over legal next orders.

## 3. Constraints, assumptions and why I split it this way

Constraints:

- Same for all routes (S5 to S7): the shop, gamma = 0.95, the scoring rule from S1 (exact, no
  simulation noise), the seeds 0..9. A route never scores itself.
- S2 may only use the simulator and only order-up-to rules, so it can't find a rule outside that family.
- S3 may use P and R but no days of experience. It stops on a tolerance of 1e-6 tenge.
- S4 may only use days of experience, never P or R, and may only choose legal orders. The cut at
  day 100 is truncation, not termination, so the last update still looks at the next stock.
- S6 changes only the delivery fee. Everything else stays as in S5.
- S7 gives both sample-based routes the same days. Where that is not possible (the sweep needs at
  least 2,200), the extra days are shown, not hidden.
- S8 may only quote numbers the notebook printed, with the shop, fee, seeds and days.

Assumptions:

| Assumption | Where it matters |
|---|---|
| Demand has a fixed distribution and days are independent. | S1; S3 (the table is right every day); S4 (old days are still useful) |
| Zero lead time, lost sales, capacity 10, like the lecture shop. | S1, and all routes through it |
| The table given to value iteration is exactly the shop the other routes simulate. | S3, and through it the optimum used in every regret |
| gamma = 0.95 and an endless shop describe what the manager wants. | S1, S8 |
| 10 seeds are enough to see how much one run varies. | S5 to S7, S8 |
| Q-learning's default settings (alpha 0.5 decaying with half-life 50, epsilon 0.2) are reasonable. | S4, S7 |

Why this split: I split by what each part is allowed to know. S1 knows everything, S3 knows the
model, S2 and S4 only have the simulator, and S5 to S8 only see results. That matches the question of
the lab (which route to trust given what you know), keeps the scoring rule outside every route so no
route gets an advantage, and puts each function I write into exactly one subproblem.

Alternative split I rejected: splitting by notebook part (Part 1 shop, Part 2 routes, Part 3 lecture
comparison, Part 4 fee, Part 5 results). Those boundaries follow the order of the notebook, not the
data. The same comparison would show up twice (Part 3 and Part 4b) as two different subproblems, value
iteration and Q-learning would be in one part even though they need different inputs, and the scoring
rule would not have its own subproblem, so nothing would make sure it is the same for all routes. I
also thought about just "model-based" vs. "model-free", but the sweep is neither and doesn't fit.

The assumption that would hurt most if wrong: that the table used by value iteration is the real shop.
Every regret is measured against value iteration's optimum. If P were wrong (for example the demand
was estimated badly), the "optimum" would be optimal for a different shop, all regrets would be
measured against the wrong number, and recommending the model-based route would depend on a model a
real manager might not have.
