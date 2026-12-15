# Revise g5: Card 0 (map), Card 8 (side by side), Card 10 (bridge + cheat sheet)

Inputs: the writer's notes, the cold-reader review (C) and the technical review (T).

Result (checker `(no violations)` on all three):

| card | prose words | inline TeX | pages (before → after) | port |
|---|---|---|---|---|
| r00 | 752 (budget 300–900) | 0 | 2 → 2 | 9506 |
| r08 | 1,765 (700–1,800) | 0 | 4 → 4 | 9507 |
| r10 | 1,571 (500–1,600) | 32 (cap 40) | 3 → 3 | 9508 |

Figures are regenerated from their scripts, then re-inserted with `plans/figs/insert_svgs.py`:
- `plans/figs/r00_tree.py` → `out/r00_f1.svg`
- `plans/figs/r08_when.py` → `out/r08_f1.svg`

## Critical: the symmetric clip (T, in all three cards; C critical + minor)

The old text said "a sample stops pushing once its ratio leaves 1 ± 0.2". That drops the asymmetry that Field Guide §3.4.3–3.4.4 and Card 3 stress. Every instance now names both sides and says the penalty is never capped.

- **r00, thread 1:**
  - "a good action stops being pushed up once it is 20 % more likely than when collected, and a bad one once it is 20 % less likely. An action that moved the wrong way is pushed back in full (Card 3)."
  - "Moved the wrong way" covers both uncapped cases.
- **r08, item 3:** "stops a good action's push past a ratio of 1.2 and a bad one's below 0.8, but never caps the penalty when a bad action grows more likely."
- **r10:**
  - Item 2 got the same two-sided rule.
  - The Phase 0 gate answer now ends "…and the penalty for moving the wrong way is never capped."
  - The cheat-sheet PPO idea cell now reads "reuse a batch; cap the gain, never the penalty". This is the §3.4.4 sentence; the window itself is in the equation and knob cells.

## Major

- **T/C, r10 REINFORCE gate answer.**
  - It now states the trick: ∇p = p ∇log p, for p the probability of a whole episode.
  - It then says the gradient becomes an average over your episodes of the return times ∇log π, that the dynamics drop out, that the reward needs no gradient, and that a baseline cuts noise without bias.
  - The old wording read as E[R]·∇log π.
- **C, r10 cheat-sheet legend.**
  - Added `<p class="symbols">` between the table and the takeaway.
  - It defines every symbol in the table: G_t, ρ_t, δ_t, d, φ̄/θ̄, μ, z, σ_sm/κ, a_low/a_high, 𝓑, 𝓓_on/𝓓_off, 𝓜 and o_i.
  - Inline TeX is 32, under the cap of 40.
- **T/C, r08 "the judge made the difference".**
  - The claim is now sourced to the Lab 3 ablation, not the ladder.
  - The text explains that AWAC's row also differs from AWR's in actor settings and in 100k online steps.
  - Numbers: Monte-Carlo Â with AWAC's exact actor update gave 34.0 % [28.9, 39.5], against 54.0 % [46.0, 61.8] with the Q critic.
  - Checked in FACTS.md §6.2 item 2b. The text was split into two paragraphs to keep ≤ 4 sentences each.
- **T, r10 item 3 AWR on flow matching.** Now "it can multiply a flow-matching loss unchanged; for flow matching that swap is a well-tested heuristic, not a theorem (Field Guide §4.6.1)". Checked against ch04 L681, which sits under h3 4.6.1.
- **T/C, r08 TD3 "needs two".**
  - Now: "TD3 puts no leash on the policy: its actor follows the critic's slope, so TD3 guards the critic (the lower of two, smoothed targets) and slows the actor (one step per two critic steps)."
  - Added the cold reader's three-grasps line: PPO stops a3 at 0.40, AWR at β = 1 gives it 84.4 %, TD3 all of it.
- **C, r10 item 7 (four knobs in one sentence).**
  - Title is now "Three temperatures and a dial." (also T).
  - Then "Part III adds two more: the flow's noise temperature … (tuned to 0.7–0.9), and RECAP's dial sets how hard to ask for "good". That dial is β in π*0.6 and α in LeHome, so read each letter by its paper."
- **C, r00 calc block.**
  - Line 2 now states the old (data's) policy at 1/3 each.
  - The rows are labelled "from a nudge to all in on a3".
  - PPO: "a3 pushed up until its probability is 0.40 (1.2 × its old 1/3)".
  - AWR and TD3 rows name a1 / a2 / a3.
  - The blank line was dropped to keep the card at 2 pages.
  - r10 item 2 got "a3's push stopped once its probability reached 0.40, 1.2 times its old 1/3."
- **C, r00 figure.** "Â grades the data-maker:" became "Â is one episode's luck:", which matches Card 4's "lucky episode" framing. The label width was measured: 106.8 of 140 px.
- **C/T, r08 number discipline.**
  - The 50k / 300k paragraph is split so no sentence has more than 3 numbers.
  - The robot-time sentence became "On a real robot those steps are hours of driving. 50k env steps are 2.8 h; SAC's full run would be 16.7 h."
  - The paragraphs were regrouped to keep ≤ 4 sentences each.

## Minor (all applied unless noted)

- **r00:**
  - "Where to start" moved up into the intro paragraph, merged with a shorter intro to keep 2 pages.
  - Deleted the padding sentence under "The four threads".
  - Thread 4 adds "AWAC also draws actions from π for its baseline."
  - RECAP is glossed as "feeds the advantage in as a "good" or "bad" tag (RECAP, Gentle Chapter 13; Card 10)".
  - DDPG→TD3 label "Q's errors lean up:".
- **r08 text:**
  - The ladder intro says the collector and random rows are single 100-episode runs. Checked: Wilson [25, 43] and [0, 4] intervals.
  - Ladder rows now run in lab order, with the anchors last.
  - Intervals written as [25, 43] and [0, 4].
  - Takeaway: "whether it can leave the data" replaces "reach".
  - Line 102 now says "built to reuse each env step, at far more compute per step … led PPO only at 50k", per the FACTS §8.13 MUST-NOT.
- **r08 tables:**
  - The compute column header is "Compute (rough, from your CPU runs)".
  - AWAC compute now says "on one busy core".
  - AWR critic cell: "V (on your rover, the collector's PPO critic); Â = Monte-Carlo return − V". Checked in `lab2_collect.py:106-113` and FACTS §6.2 item 2b.
- **r08 Figure 8.1:**
  - The fall-through box reads "Otherwise: one env, and steps are dear".
  - The Part III box is now palette green #eef6f0/#4a8a5c with a 2.2 stroke. That is T's colour plus C's thicker stroke.
  - The caption glosses RECAP.
- **r08 matched-steps table, changed from C's proposal.** C asked for per-seed values on a second line (`<br>`). That pushed the card to 5 pages, so I gave per-seed values their own columns instead: SAC pooled | SAC per seed | PPO pooled | PPO per seed. These scan down a column just as well. The 50k reading became "SAC ahead, by an uncertain amount"; the p ≈ 0.16 sentence below carries the detail.
- **r10 list items:**
  - Item 1: "SAC three times per update …, RLPD twice when its entropy backup is off" (FG §7.5). The 3,600 is now explained as "one per number at each of its ten sampling steps", checked in Gentle §10.5.
  - Item 3: "never gets any weight".
  - Item 4: "LeHome's policy carries its own value head, and RECAP turns each advantage into a "good" or "bad" tag".
  - Item 5: "ten sampling steps, one network call each".
  - Item 6: "Part III's VLA-RL loop … PPO is left behind there". Checked: Gentle §12.4, Fig 12.6.
- **r10 gate answers:**
  - Phase 1 (a): "under both the current and the old policy".
  - Phase 1 (c) SAC: now says why. Entropy is priced and estimated from −log π of a fresh sample, and the actor climbs the critics through an action built from noise by the network.
  - RLPD: adds "it assumes the prior data stays in the offline buffer (Field Guide §7.4.4)".
- **r10 cheat sheet:**
  - REINFORCE equation uses G_t (FG §2.3).
  - The A2C equation is the up-to-5-term sum of discounted δ's (SB3 n_steps 5, gae_lambda 1.0).
  - The TD3 target action has the outer clip to the action box (FG §5.6.7).
  - Labels: "(not tested here)" on TorchRL, "(from the docs, not run)" on rsl_rl, "(JAX, frozen since 2023, not run)" on ikostrikov/rlpd.
- **r10 list split (C).** The two `<ol>`s are merged back into one. Page 1 is now full; item 7 continues on page 2, and the h2 is not orphaned.

## Declined or changed

- **T's r00 thread-1 wording ("moved 20 % the way its advantage asks").** I used C's plainer "20 % more likely / 20 % less likely" form plus T's "pushed back in full" clause. The facts are the same.
- **C's r08 `<br>` per-seed layout.** Replaced by separate columns; reason above.

## Layout notes

- **r00:** the edits first spilled to 3 pages. Merging the intro with "Where to start" and dropping the calc block's blank line brought it back to 2.
- **r08:** the ladder table (`keep`) still sits at the top of page 4, which leaves the bottom quarter of page 3 blank. That is the same as before the revision.
- **r10:** the cheat sheet, its legend, the takeaway and the Field Guide line all fit on page 3. The column widths are now 9/16/35/9/15/16 %, and the PPO, A2C and REINFORCE cells were shortened. The TD3 equation was checked at 140 dpi: it fits its cell.
