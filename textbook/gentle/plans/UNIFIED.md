> **Note (2026-12-14):** where this file conflicts with `AUDIT-RULINGS.md` (the post-draft audit), the rulings win — e.g. "score" now means only a critic's number, Ch12 has 7 figures, \(d_k\)'s k means key.

# UNIFIED.md: binding decisions for the gentle edition, Chapters 8–13

Written 2026-12-14 by the unifying editor. I read all six plans (`ch08.md` to `ch13.md`), `GENTLE.md`,
`check_gentle.py` and `gentle/frontmatter.html`, and I re-ran all five planner scripts. Every planner
script exits 0 and reproduces the output pasted in its plan.

Every number in this file was recomputed by **`plans/unified_numbers.py`**. Its code is in Appendix A
and its output in Appendix B (also saved as `plans/unified_numbers_output.txt`). Labels such as [U3]
point to sections of that output.

**Authority.** Where a chapter plan and this file disagree, this file wins. Each drafter reads:
1. their own plan;
2. §0 (the decisions);
3. their amendments in §4;
4. §5 (figures);
5. their rows in §6 (cross-references).

Anything this file does not mention stays as the plan says.

---

## 0. Decisions at a glance

**D1. Two mixes, kept apart on purpose.**
- The *straight-line mix* is used in Ch8, Ch10, Ch11, Ch12 and Ch13: point = (1 − u) × draw + u × action.
- The *diffusion mix* (variance-preserving: signal share² + noise share² = 1) is used in Ch9 only.
- Why: Ch8's refinement step, "move 1/(steps left) of the way to the guess", is exactly Ch10's Euler
  step. The numbers are identical [U1, U3]. Diffusion really does use the variance-preserving mix.
- Bridges: each side gets one bridging sentence, in §9.1 and in Ch8's deeper box D2. Section 10.1 owns
  the picture of the two roads.

**D2. One sampling draw, +0.30, in Ch8, Ch9, Ch10 and Ch11.** Ch9 changes from 0.5 to +0.30. Lucas
watches one draw pass through every machine:

| Machine | Where | +0.30 lands at |
|---|---|---|
| Straight line, 4 steps | Sections 8.5 and 10.4 | +0.869 |
| Diffusion, 3 network calls | Section 9.3 | +0.835 |
| Straight line, 10 steps | Sections 8.5 and 11.4 | +0.834 |
| Exact path | Section 10.3 | +0.800 |

**D3. One training line.**
- The line: draw −0.5 to the demo +1.0, at flow time 0.5. The point is 0.25, the line's arrow 1.5, a
  half-trained output 1.1, and the loss 0.16.
- Section 10.2 owns it. Ch11 now uses it for L_flow, and Ch13 already used it.
- Ch9 mixes the same pair the diffusion way: noisy action 0.2 at medium noise, noise guess −0.3, loss
  0.04.
- Ch12 keeps its own attempt, +0.8, but moves it to the same draw and flow time (u = 0.3 becomes
  0.5).

**D4. The draw −0.5 is also Ch13's sampling draw.**
- Untagged, the training line's own draw samples to −1.0, a left swing.
- The tag "good" sends it to +0.8.
- Section 10.3 must state the −1.0 landing in its main line (exact path; −0.909 after four steps).

**D5. Two mug pools, labelled every time, never merged.**
- **Pool A, "six attempts on the arm"** (owner Ch12; also used by Ch11's success head). The attempts
  are −1.0, −0.5, +0.2, +0.4, +0.8 and +1.0; three clear the mug.
- **Pool B, "the six demonstrations, scored by a critic"** (owner Ch13; Ch10 §10.6 previews it). The
  scores are −0.9, −0.2, +0.1, +0.6, +1.8 and +0.3.
- Why two: Pool A's advantages are all ±0.5, so a percentile cut on them is all ties and Ch13's core
  intuition I4 dies. Pool B's demos all clear the mug, so PPO's success-or-failure story in Ch12 needs
  attempts that can fail.

**D6. Success means the swing clears the band: |a| ≥ 0.6.**
- Pool A clears 3 of 6, so the success head's guess (Ch11) and the "usual outcome" (Ch12) are both
  0.5, and the advantages are +0.5 and −0.5.
- Ch11's 0.554 (= 1 − 0.446, a Gaussian's clear rate, but the VLA is a flow policy) is withdrawn.

**D7. Temperatures.**
- Ch12 and Ch13 compute AWR at temperature 0.5.
- Section 10.6 keeps temperature 1, which is LeHome's setting (P ∝ e^clip(A,−2,2)). Ch13 cites it.
- The temperature is always the word "temperature". β never appears in a main line.

**D8. Slimmer notation.**
- `K` as a step count and `β` as a temperature are removed from every main line. `K` now means only
  attention keys (Ch11).
- α appears only inside Ch9's ᾱ_k. ε appears only in papers boxes.
- 27 new symbols across six chapters (§2).

**D9. "The dial" means only Ch13's guidance scale g.** Ch9 and Ch12 say "knob" or "setting".

**D10. One vocabulary for the flow story:** draw, point, arrow, the line's arrow, guess, output, flow
time, needed draw, plausibility, perfect network (§2.2).
- Ch8's "candidate" becomes "point".
- Ch12's "blend" becomes "point", and its "guess 1.0" becomes "output 1.0".
- "Guess" always means â.

**D11. The log-probability bill uses Lucas's own PPO settings.**
- The settings: SB3's default `n_epochs = 10`. Verified from file: `stable_baselines3/ppo/ppo.py:87`.
  `rl-rover/train_rover.py` builds `PPO("MlpPolicy", vec_env)` with the defaults.
- The bill: 360 numbers × 10 steps = 3,600 backward passes per log-probability. PPO needs one when the
  chunk is collected and one per epoch, so 11 × 3,600 = 39,600 per chunk per update. A Gaussian needs
  11 formula evaluations [U3b].
- Withdrawn: "4 epochs", 18,000, 4,608,000 and 1,280.

**D12. Exact numbers replace Monte Carlo wherever a share is quoted.**
- Ch9's per-level guess shares are 100 / 97.2 / 51.8 / 0.3%, not 52.1 and 0.2%.
- Ch11's ten-step population is 50 / 50 / 0.04%, not 50.2 / 49.8 / 0.03%. The 0.03% even contradicted
  Section 8.5's exact 0.04%.

**D13. Owners and reminders.**
- Each concept has one owner section (§3). Other chapters recall it in at most 2 sentences plus
  "Section N.x".
- `box reminder` ("Quick reminder") is used only for Chapters 1–7 ideas (GENTLE rule 9 and the
  frontmatter's promise). A recap of an earlier gentle section is an inline paragraph of at most 4
  sentences.

**D14. One figure palette, aligned with the cover in `frontmatter.html`.**
- Left swings blue `#4878a8`, right swings green `#4a8a5c`, noise orange `#b0703a`, the average or a
  collision red `#b04a4a`.
- The mug band is a red tint: `fill="#b04a4a" fill-opacity="0.08"`.
- Flow time and steps run left to right; the action axis is vertical, positive up.
- Chapter-specific colour meanings are allowed only when the first caption states them (Ch12: outcome;
  Ch13: tag). Details are in §5.

**D15. Cross-references cite `<h2>` sections only** ("Section 10.4"), never N.x.y.

**D16. Section 10.4's step-count figure compares the roads.** The right panel of g10f5 becomes "straight
road versus diffusion road at 2, 3, 4, 5 and 10 steps" [U3]. That is new information and Ch10's
thesis. It replaces a re-print of Section 8.5's bars.

**D17. Section 9.6's curved road uses numbers Ch9 already has.** These are its KE1 table for the training
pair: at signal share 0.6 the diffusion road is at +0.20, where a straight road would be at +0.40.
The draw-0.5 overshoot example (peak 1.118) is dropped.

**D18. Section 10.5 owns the stretch count.** Ch8's deeper box D3 keeps the idea and points to
Section 10.5. Ch10 presents the four stretches as new, not as a recall of an optional box.

---

## 1. The canonical mug toy, extended (binding values)

**Rounding rules (all chapters).**
- Prose: actions to two decimals (+0.87); percentages to one decimal (44.6%), or whole when exact.
- Hand tables follow the owning plan's precision. Ch8 uses 3–4 decimals. Ch10 and Ch13 use 4 decimals
  with halves rounded up (`ROUND_HALF_UP`), and show the fifth decimal where halving makes a tie.
- Never quote Monte Carlo when an exact value exists.
- Inside TeX use ASCII `-` and `\div`. Use the Unicode "−" only in prose and calc blocks
  (check_gentle rejects non-ASCII inside TeX).

### 1.1 Fixed by GENTLE.md (unchanged) [U0]
- The action a is one number: −1 is a left swing, +1 a right swing. The mug band runs from −0.6 to
  +0.6.
- The six demos are −1.2, −1.0, −0.8 (left) and +0.8, +1.0, +1.2 (right).
- The single Gaussian fit has mean 0.0, sd 1.0132 and variance 6.16/6 = 1.0267.
- In the mug: 2 × 0.7231 − 1 = 0.4462, so 44.6% (exact 0.44625). It clears 55.4%.

### 1.2 The straight-line machine (owner Section 8.5; reused in 10.4, 11.4 and 13.3) [U1, U3]

| Step | Point | Guess â | Right share | Next point | Arrow (Ch10) | Stretch (Ch10) |
|---|---|---|---|---|---|---|
| 1 (flow time 0) | +0.3000 | 0.0000 | 50.0% | +0.2250 | −0.3000 | 0.7500 |
| 2 (0.25) | +0.2250 | +0.1017 | 55.0% | +0.1839 | −0.1643 | 0.8164 |
| 3 (0.5) | +0.1839 | +0.3441 | 67.2% | +0.2640 | +0.3204 | 1.3623 |
| 4 (0.75) | +0.2640 | +0.8691 | 99.5% | **+0.8691** | +2.4203 | 0.3398 |

- **Stretches.** Total stretch 0.2834. Density at 0.869 = 0.3814 / 0.2834 = 1.346 (log +0.297). This
  is Ch10's job (D18).
- **Second draw (Ch8 only).** −0.40 runs −0.3000 → −0.2451 → −0.3451 → −0.8911.
- **More steps from +0.30.** Ten steps land at +0.834 (Ch8, Ch11). The exact path lands at +0.800.
- **The draw −0.5.** Four steps land at −0.909; the exact path lands at −1.000.
- **Share of samples ending in the mug, perfect network.** These are exact (from the draw threshold):

  | Steps | 1 | 2 | 3 | 4 | 5 | 10 |
  |---|---|---|---|---|---|---|
  | In the mug | 100% | 52.07% | 18.99% | 7.63% | 3.04% | 0.04% |

- **Exact landings (Section 10.3).**
  - −1.8 and −1.2 land on −1.2. −0.7 and −0.5 land on −1.0. −0.25 lands on −0.8.
  - +0.3 lands on +0.8. +0.7 lands on +1.0. +1.2 and +1.8 land on +1.2.
  - The bell's sixths split at ±0.4307 and ±0.9674.
- **Gaussian scores (Section 8.6).**
  - a = 1.0: log-density −1.419, density 0.242.
  - a = 0: density 0.394. Ratio 1.63.

### 1.3 The diffusion mix (Ch9 only) [U2]

**Named levels** (signal share, noise share): light (0.96, 0.28), medium (0.6, 0.8), heavy (0.28, 0.96)
and pure (0, 1). They sit near cosine-100 levels 17, 59, 82 and 100. No other chapter uses the words
light, medium or heavy for noise.

**The training pair mixed.** Demo +1.0 with draw −0.5 gives:
- light: 0.96 − 0.14 = 0.820;
- medium: 0.6 − 0.4 = 0.200;
- heavy: 0.28 − 0.48 = −0.200.

**The training example.** Noisy action 0.2 at medium noise, label −0.5, output −0.3, loss
(−0.2)² = 0.04.

**The table at 0.2, medium** (unchanged from the plan):
- plausibilities 0.5162, 0.6065, 0.6968, 0.9406, 0.8825, 0.8096;
- sum 4.4522;
- guess 0.823 / 4.453 = 0.185.

**Share of best guesses inside the mug, by level** (exact quadrature; replaces the Monte Carlo
numbers):

| Level | pure | heavy | medium | light |
|---|---|---|---|---|
| Share inside the mug | 100% | 97.2% | **51.8%** | **0.3%** |

Print medium as "about half (51.8%)".

**NEW sampling trace from +0.30** (pure → medium → light → clean, the DDIM rule). This replaces the
start 0.5.

| Call | Noisy action | Guess â | Implied noise | Re-mix at next level | Result |
|---|---|---|---|---|---|
| 1 (pure) | +0.3000 | 0.0000 | +0.3000 | 0.6 × 0 + 0.8 × 0.30 | +0.2400 |
| 2 (medium) | +0.2400 | +0.2208 | +0.1344 | 0.96 × 0.2208 + 0.28 × 0.1344 = 0.2120 + 0.0376 | +0.2496 |
| 3 (light) | +0.2496 | +0.8347 | −1.9705 | clean: the guess itself | **+0.8347** |

- **Call 2's table at 0.24, medium.**
  - Needed draws: +1.200, +1.050, +0.900, −0.300, −0.450, −0.600.
  - Plausibilities: 0.4868, 0.5762, 0.6670, 0.9560, 0.9037, 0.8353; sum 4.4249.
  - Right share 60.9%; guess 0.2208.
  - It is nearly the 0.2 table, so the drafter may say "the same table at 0.24 instead of 0.2 gives
    0.221" instead of printing a second full table.
- **Call 3's table at 0.2496, light.**
  - Plausibilities: 0.0000, 0.0001, 0.0014, 0.1802, 0.0400, 0.0056; sum 0.2272.
  - Right share 99.4%; guess 0.8347. The demo +0.8 carries 0.1802 / 0.2272 = 79%.
- **Second start.** −0.4 ends at −0.8529 (unchanged).
- **Starts that still end in the mug.** Any start with |start| < 0.107.
- **DDPM, fresh draws (−0.5, +0.5), from +0.30.** The run is −0.4000 → −0.2214 → −0.8237: identical to
  the run from 0.5. At pure noise the DDPM rule keeps none of the start, so the first fresh draw alone
  decides. State this in one sentence: it is a clean contrast with DDIM, where the start decides.
  Keep and fresh shares are as in the plan (step 2: keep 0.0613, fresh 0.2732; 100 levels at step 50:
  0.6789 and 0.1722).
- **DDIM sweep** (cosine, 100 levels, perfect network, start drawn from the bell, exact quadrature):

  | Steps | 1 | 2 | 3 | 4 | 5 | 10 | 20 |
  |---|---|---|---|---|---|---|---|
  | In the mug | 100% | 52.52% | 22.03% | 10.78% | 5.52% | 0.25% | 0.00% |
  | +0.30 ends at | +0.000 | +0.282 (in the mug) | +0.630 | +0.863 | +0.893 | +0.868 | (do not print) |

  Do not print the 20-step endpoint (0.8347): it equals the 3-call trace to 4 decimals by
  coincidence and would confuse.
- **Cosine level 50.** ᾱ = 0.4938, signal 0.7027, noise 0.7114 (plan unchanged).
- **The curved road (D17), training pair, by signal share.**

  | Signal share | 0 | 0.28 | 0.6 | 0.96 | 1 |
  |---|---|---|---|---|---|
  | Diffusion road | −0.500 | −0.200 | +0.200 | +0.820 | +1.000 |
  | Straight road | −0.500 | −0.080 | +0.400 | +0.940 | +1.000 |

### 1.4 The training line and the six lines through its midpoint (owner Sections 10.2–10.3) [U3]
- **Points on the line.** Flow time 0, 0.25, 0.5, 0.75, 1 gives −0.500, −0.125, +0.250, +0.625,
  +1.000.
- **Training step.** Target 1.5, output 1.1, loss 0.16, slope −0.80.
- **The collision pair.** Demo −1.0 with draw +1.5 also passes 0.25 at flow time 0.5, with target
  −2.5. The best single answer is −0.5 (score 4.00).
- **Six lines through 0.25 at flow time 0.5.**
  - Needed draws: +1.70, +1.50, +1.30, −0.30, −0.50, −0.70.
  - Plausibilities: 0.2357, 0.3247, 0.4296, 0.9560, 0.8825, 0.7827; sum 3.6112.
  - Averaged arrow 0.4057; guess 0.4529 (print 0.453); right share 0.73.
- **Perfect arrows at this point**, a shared reference:

  | Demos used | Arrow | Used in |
  |---|---|---|
  | All six | +0.4057 | Section 10.3 |
  | Right three ("go around the right") | +1.4736 | Ch11 drafter note |
  | Good four | +0.9704 | Section 13.3 |
  | Not-good two | −2.6683 | Section 13.3 |

### 1.5 Pool A, "six attempts on the arm" (owner Section 12.3; Ch11 uses its 0.5) [U5]
- **The pool.**
  - Attempts −1.0, −0.5, +0.2, +0.4, +0.8, +1.0; rewards 1, 0, 0, 0, 1, 1.
  - The usual outcome is 0.5 (= the success head's guess), so the advantages are ±0.5.
- **AWR weights at temperature 0.5.**
  - A success weighs e = 2.7183 and a failure 1/e = 0.3679. The sum is 9.2585.
  - Each success gets 29.4% and each failure 4.0%. The three successes get 88.1%.
  - In 1,000 draws: 294 per success, 40 per failure. A success is copied 7.389 times as loudly.
- **The temperature sweep** (share of the three successes):

  | Temperature | ∞ | 2 | 1 | 0.5 | 0.25 |
  |---|---|---|---|---|---|
  | Successes' share | 50% | 62.2% | 73.1% | 88.1% | 98.2% |

- **LeHome facts.** The sampler cap e^4 = 54.60. 40 min / 30 s = 80 episodes per checkpoint. A ×0.98
  decay halves after 34.3 rounds.

### 1.6 PPO on the mug (owner Section 12.1) [U5]
- **The setup.** The Gaussian with sd 1.0132. The attempt a = +0.8, advantage +0.5. The mean moves
  0 → 0.2 → 0.4.
- **Heights:** 0.2883, 0.3304, 0.3642. **Ratios:** 1.146, then 1.263. The ratio reaches 1.2 at mean
  0.2846.
- **Scores:**
  - step 1: min(0.573, 0.573);
  - step 2: min(0.632, 0.600) = 0.600, which is flat.
- **Log-heights:** −1.2438 and −1.1074; difference 0.1364.
- **Noise against the window:** a log wobble of ±0.7 gives ratios 0.497 to 2.014. That span is 3.8 ×
  the 0.8–1.2 window.

### 1.7 The weighted flow step (Section 12.3; changed from flow time 0.3) [U5]

| Attempt (advantage) | Point at u 0.5 | Line's arrow | Output | Miss | Squared | Weight | Weighted | Slope |
|---|---|---|---|---|---|---|---|---|
| +0.8 (+0.5) | −0.25 + 0.40 = **+0.15** | 1.3 | 1.0 | −0.3 | 0.09 | 2.7183 | 0.2446 | −1.631 |
| +0.4 (−0.5) | −0.25 + 0.20 = **−0.05** | 0.9 | 0.6 | −0.3 | 0.09 | 0.3679 | 0.0331 | −0.221 |

### 1.8 Ch11's losses and heads on the canonical line (changed) [U4]
- **L_flow.** Section 10.2's line, paired with the words "go around the right of the mug". The output
  1.1 against the target 1.5 gives L_flow = 0.16.
- **L_text and L_post.**
  - L_text = −ln 0.6 = 0.511.
  - L_post = 0.511 + 10 × 0.16 = 0.511 + 1.600 = 2.111.
  - Actions' share: 1.6 / 2.111 = 75.8%. Without the 10 it is 0.671, and the actions get about 24%.
- **The success head.**
  - It guesses 0.5 (Pool A).
  - Candidates: −1.0 (clears) has target 1 − 0.5 = +0.5; −0.5 (hits the mug) has target
    0 − 0.5 = −0.5. These are Ch12's advantages.
  - Its loss when the swing clears: BCE = −ln 0.5 = 0.693.
- **The chunk head.**
  - It says 0.2 for −1.0, so MSE (0.2 − 0.5)² = 0.09.
  - Without `.detach()`: the slope on the success guess is 2(0.2 − 1 + 0.5) = −0.60, and the loss is
    zero at a guess of 0.8.
  - With `.detach()`: the slope on the chunk output is 2(0.2 − 0.5) = −0.60.
- **The heads loss (KE3).**
  - 0.16 + 0.05 × 0.693 + 0.1 × 0.09 = 0.160 + 0.035 + 0.009 = 0.204. Actions get 0.160 ÷ 0.204 = 0.78,
    about 78%.
  - With every weight 1: 0.16 + 0.693 + 0.09 = 0.943, and actions get 17%.
- **Words pick the mode.** From +0.30 with ten steps:

  | Instruction | First arrow | Lands at (10 steps) | Exact landing |
  |---|---|---|---|
  | None | −0.30 | +0.834 | +0.800 |
  | "Left" | −1.30 | −0.947 | −1.000 |

  - Population with no instruction (exact): 50% left, 50% right, 0.04% in the mug.
  - Population with "left": every draw lands left (the highest landing is −0.800).
  - The plan's rounded-velocity table (2 decimals, positions to 3) stays as it is.

### 1.9 Pool B, "the six demonstrations, scored by a critic" (owner Ch13) [U6]
- **The scores.** −0.9, −0.2, +0.1, +0.6, +1.8, +0.3; mean +0.28.
- **AWR shares:**

  | Temperature | Shares, −1.2 … +1.2 | Two not-good | Right |
  |---|---|---|---|
  | 0.5 | 0.4, 1.5, 2.8, 7.6, 83.6, 4.2% | 1.9% | 95.3% |
  | 1 | 3.5, 7.1, 9.6, 15.8, 52.4, 11.7% | 10.6% | 79.8% |
  | 2 | 8.4, 12.0, 13.9, 17.8, 32.5, 15.4% | 20.4% | 65.7% |

- **The cut.** The 30th percentile is −0.05, giving 4 good and 2 not good. The median cut is +0.20.
  - If the critic drifts by +0.3, the percentile cut becomes +0.25 and no tag changes.
  - A cut at zero would flip −1.0 to good.
- **Counting.** Right 1 × 0.5 = 0.5; left 1/3 × 0.5 = 0.1667; P(right | good) = 0.75.
- **One Gaussian on the good four.** Mean 0.55, sd 0.7921, 45.2% in the mug.
- **The four-step hand table from −0.5** (4 decimals, halves up):
  - No tag: −0.5000 → −0.3750 → −0.3062 → −0.4213 → −0.9090.
  - Good: −0.5000 → −0.2375 → −0.0013 → +0.2324 → +0.8583.
  - With 400 steps: −1.0000 and +0.8000.
- **The dial** (4,000 quantile draws, 400 steps):

  | g | Counting rule | Flow, right share | Per-demo shares, −1.2 … +1.2 | Draw −0.5, four steps |
  |---|---|---|---|---|
  | 0 | 50% | 50% | 1/6 each | −0.909 |
  | 1 | 75% | 75.05% (print 75%) | 0, 0, 24.9, 25.1, 25.1, 24.9 | +0.858 |
  | 2 | 90% | 92.4% | 0, 0, 7.6, 23.3, 33.2, 35.9 | +0.972 |
  | 3 | 96.4% | 98.4% (print "about 98%") | 0, 0, 1.6, 12.7, 36.4, 49.4 | +1.028 |
  | 5 | 99.6% | 99.98% | 0, 0, 0, 0.9, 21.1, 78.1 | +1.088 |
  | 7 | 99.95% | 100% | 0, 0, 0, 0, 4.3, 95.7 | +1.128 |

  g13f6 may keep its 2,000-draw heights: they differ from these by at most 0.2 points.

### 1.10 Section 10.6's weighted preview (Pool B at temperature 1, LeHome's setting) [U3c]
- **Weights:** 0.41, 0.82, 1.11, 1.82, 6.05, 1.35; sum 11.55.
- **Shares:** 3.5, 7.1, 9.6, 15.8, 52.4, 11.7%. Right swings get 79.8% (print 80%).
- **The weighted flow** (exact):
  - The draw −0.5 flips from −1.0 to +0.8.
  - The draw +0.30 moves from +0.8 to +1.0.

### 1.11 The bill (owner Section 10.5; Ch12 recaps) [U3b]

| Item | Flow policy | Gaussian |
|---|---|---|
| Sample one chunk | 10 network calls | one formula |
| One log-probability | 360 × 10 = 3,600 backward passes | one formula |
| One PPO update, per chunk (collect once, 10 epochs) | 11 × 3,600 = 39,600 passes | 11 formula evaluations |

### 1.12 Straight road against diffusion road (owner Section 10.4, new g10f5 right panel) [U3]

| Steps | 1 | 2 | 3 | 4 | 5 | 10 |
|---|---|---|---|---|---|---|
| Straight (Section 8.5) | 100% | 52.1% | 19.0% | 7.6% | 3.0% | 0.04% |
| Diffusion (Section 9.4) | 100% | 52.5% | 22.0% | 10.8% | 5.5% | 0.25% |

Caption caveat: "a perfect network on the mug, with evenly spaced steps".

### 1.13 Facts I verified from file (VFF), so drafters may cite them

**LeRobot.** Vendored at `/mnt/Storage/projects/hil-serl/vendor/lerobot`, HEAD `4cec234f`.

| File and line | What it says | Used by |
|---|---|---|
| `policies/pi0/modeling_pi0.py:594-596` | `x_t = time_expanded * noise + (1 - time_expanded) * actions`; `u_t = noise - actions` | Ch10 rig box A |
| `policies/common/flow_matching.py:19-21` | the loop is shared by pi0, pi05, smolvla and eo1 | Ch10 rig box A |
| `policies/common/flow_matching.py:72` | "from t=1 (noise) to t=0 (actions)" | Ch10 rig box A |
| `policies/common/flow_matching.py:96` | `dt = -1.0 / num_steps` | Ch10 rig box A |
| `policies/common/flow_matching.py:117` | `x_t = x_t + dt * v_t` | Ch10 rig box A |
| `policies/pi0/configuration_pi0.py:36` | `chunk_size: int = 50` | Ch10 rig box A |
| `policies/pi0/configuration_pi0.py:44` | `num_inference_steps: int = 10` | Ch10 rig box A |
| `policies/pi05/configuration_pi05.py:25` | 224-pixel images | Ch11 rig box B |
| `policies/pi05/configuration_pi05.py:31–32` | `gemma_2b`, `gemma_300m` | Ch11 rig box B |
| `policies/pi05/configuration_pi05.py:36–37` | `chunk_size` 50, `n_action_steps` 50 | Ch11 rig box B |
| `policies/pi05/configuration_pi05.py:44` | `num_inference_steps` 10 | Ch11 rig box B |
| `policies/pi05/configuration_pi05.py:81` | `gradient_checkpointing` | Ch11 rig box B |
| `policies/pi05/configuration_pi05.py:87–88` | `freeze_vision_encoder`, `train_expert_only` | Ch11 rig box B |

**SB3 and the rover.** `n_epochs: int = 10` at `stable_baselines3/ppo/ppo.py:87`. The rover script builds
`PPO("MlpPolicy", vec_env, verbose=1, tensorboard_log=...)` with no epoch argument.

---

## 2. Notation card

### 2.1 Symbols (new ones per chapter; the edition-wide total is 27, against a cap of 36)

| Symbol (TeX) | Plain name | New in | Also used in | Never means |
|---|---|---|---|---|
| `a` | an action: one swing number (or, where said, a whole chunk) | Ch8 | all | a chunk symbol with subscripts |
| `\mu` | the best guess (the bell's centre) | Ch8 | Ch12 (in words) | — |
| `\sigma` | the wobble (spread) | Ch8 | — | a diffusion schedule |
| `z` | the noise draw (what `randn` returns) | Ch8 | Ch9–Ch13 | — (papers write ε) |
| `\hat a` | the guess of the finished action | Ch8 | Ch9 KE3, Ch10 KE2 | the network's arrow |
| `k` | the noise level, 0 clean … 100 pure (counts down while sampling) | Ch9 | — | flow time; keys |
| `a_k`, `a_0` | the noisy action at level k; the clean action | Ch9 | — | — |
| `\bar\alpha_k` | alpha-bar, the schedule's number for level k; its square root is the signal share | Ch9 | papers boxes | a temperature; a dial |
| `\hat z` | the network's guess of the noise draw | Ch9 | — | — |
| `u` | flow time: 0 = the draw, 1 = the action | Ch10 | Ch11–Ch13 | the robot's clock t |
| `a^u` | the point at flow time u | Ch10 | Ch12 (words), Ch13 | — |
| `v_\theta` | the network's arrow (velocity) | Ch10 | Ch11; written `v` in Ch12–Ch13 | a value function |
| `Q`, `K`, `V` | query, key, value of attention | Ch11 | — | Q-function; step count; value function |
| `d_k` | the key width | Ch11 | — | — |
| `L_\text{text}`, `L_\text{flow}`, `L_\text{post}` | the named losses (one family) | Ch11 | — | — |
| `\pi_\text{old}(a)`, `\pi_\text{new}(a)` | how likely the old / new policy takes a (bell height) | Ch12 | — | model names |
| `\rho` | the ratio | Ch12 | — | a reward |
| `A` | the advantage | Ch12 | words elsewhere | — |
| `w` | the imitation weight | Ch12 | — | — |
| `c` | the tag: good, not good or none | Ch13 | — | — |
| `P(a \mid \text{good})` | the share of action a among the good-tagged demos ("\|" read "among") | Ch13 | — | division |
| `\propto` | "is proportional to": equal after rescaling to add to 1 | Ch13 | — | — |
| `g` | the dial (guidance scale) | Ch13 | — | — |
| `v_\text{good}`, `v_\text{none}` | the arrow returned when asked with each tag | Ch13 | — | — |

**Per-chapter new counts:** Ch8 5, Ch9 4, Ch10 3, Ch11 5, Ch12 5, Ch13 5.

**Reused from Chapters 1–7 and not counted:** `o`, the observation (first used in Ch9's KE2; Ch9 adds it
to its symbols line as "reused"), and
`\theta`, the network's weights (named in words; it appears only as the subscript of `v_\theta`).

**Never in any main line.** These may appear in papers boxes, with the mapping stated:
- `\epsilon` / `\varepsilon`;
- `\beta`, `\beta_k`, `\alpha`, `\alpha_k`, `\sigma_k`;
- `K` as a step count; `t`, `\tau` or `s` for flow time or noise level;
- `H`, `a_{t:t+H}`;
- `\hat A`, `\hat A_t`, `r_t(\theta)`, `L^\text{CLIP}`;
- `\mathbb E`, `\mathcal N`, `\nabla`;
- `x`, `x_0`, `x_k`;
- `\eta`, `\gamma`, `\lambda`, `\emptyset`.

Model names are HTML, never TeX: `&pi;<sub>0</sub>`, `&pi;<sub>0.5</sub>`,
`&pi;<sup>*</sup><sub>0.6</sub>`.

### 2.2 Collisions, resolved

| Collision | Resolution |
|---|---|
| k vs u vs t | `k` only in Ch9 (diffusion level, 0 clean → 100 noise). `u` from Ch10 on (flow time, 0 noise → 1 action). `t` is only the robot's clock (Ch9 pitfall, Ch10 pitfall A, papers boxes). Ch8 says "noise level" in words (1 → 0). Section 10.2 says once that flow time = 1 − noise level. Ch9 says once that Chapter 10's flow time runs the other way. |
| a vs a chunk | `a` is one number on the mug. A chunk is described in words ("30 × 12 = 360 numbers"). Section 10.4 says once that `a` may stand for a whole chunk read as one long list, and nothing in the formulas changes. |
| z vs ε | `z` everywhere. ε appears only in the papers boxes of Ch9 and Ch10 ("papers write ε for our z") and as PPO's clip ε in Ch12's papers box, flagged as a different ε. |
| β | Never in a main line. Diffusion's β_k goes in Ch9's papers box. AWR's temperature β goes in the papers boxes of Ch12 and Ch13. π<sup>*</sup><sub>0.6</sub>'s dial β goes in Ch13's papers box. Main lines say "temperature". |
| α | Only as ᾱ_k in Ch9. SAC's α is "the entropy temperature" in words. LeHome's dial α and π<sup>*</sup><sub>0.6</sub>'s loss weight α go in papers boxes only. |
| K | Attention keys only (Ch11). The step count is in words everywhere: "steps", "steps left", "step = 1 ÷ number of steps". |
| v vs V vs value | `v` is the arrow. `V` is attention values, Ch11 only, and Section 11.2 says so in one clause. A value function is always the word "value". |
| guess vs output vs arrow | "Guess" is only â, the finished-action guess. A half-trained network's number in a worked training step is "the output". The network's prediction in general is "the arrow". |
| "dial" | Only Ch13's g. Ch9's schedule is a "setting" ("re-mix one notch cleaner"). Ch12's temperature is a "knob". |

### 2.3 Words card (prose vocabulary, binding)

| Word | Meaning | First used |
|---|---|---|
| the draw | `z` | Section 8.4 |
| the point | the sample in progress on the straight line (replaces Ch8's "candidate" and Ch12's "blend") | Section 8.5 |
| noise level | Ch8's 1 → 0 progress word (= 1 − flow time) | Section 8.5 |
| the noisy action | Ch9's word for the sample in progress (KE1 label); say once "(Chapter 8's point)" | Section 9.1 |
| level / light, medium, heavy, pure | Ch9's named diffusion levels | Section 9.1 |
| signal share, noise share | the two weights of a mix; on a straight line the signal share is u and the noise share 1 − u | Section 9.1 |
| needed draw, plausibility | the draw a demo would have needed; its bell height exp(−draw²/2) | Section 9.2 (previewed in 8.5's D2) |
| perfect network | the network that returns the exact plausibility-weighted guess (never "ideal denoiser" or "oracle") | Section 8.5 |
| flow time | `u` | Section 10.1 |
| the arrow | the network's velocity output; "the line's arrow" is the training target a − z | Section 10.2 |
| step, steps left | one Euler step; the count remaining | Section 8.5 |
| stretch | how much one step widens or squeezes a tiny interval | Section 10.5 |
| usual outcome | Pool A's success rate, 0.5 = the success head's guess | Section 11.5 |
| temperature; knob | AWR's sharpness; any setting | Section 10.6 |
| the dial | Ch13's g only | Section 13.5 |
| tag: good / not good / none | Ch13's input | Section 13.1 |
| Pool A / Pool B | always by their labels: "the six attempts on the arm" and "the six demonstrations, scored by a critic" (never by the letters in the text) | Sections 12.3 and 13.1 |

---

## 3. Who teaches what (one owner per concept)

**The rule.** The owner teaches the concept in full. Every other chapter recalls it in at most two
sentences, ending with "Section N.x", unless the table says otherwise.

| Concept | Owner | Others |
|---|---|---|
| The mug toy, band, demos, 44.6% | 8.2 | One-line recall everywhere; Ch9's G1 box becomes inline |
| Squared error picks the average | 8.2 (KE2) | 9.2 recalls in one sentence (Ch9's G3 box becomes inline). 10.3 re-applies it to arrows (two-target check): allowed, new use |
| Action chunks (why; 30 × 12 = 360) | 8.3 | 9.5 (16 / 8, Diffusion Policy), 11.6 (execute 5 of 30) and 12.2 recall only |
| Noise in, sample out; the draw z | 8.4 | 9.1 and 10.2 inline recall (Ch9's G2 box deleted) |
| Many small steps; perfect network; in-mug table | 8.5 | 9.4 has its own diffusion sweep. 10.4 re-reads it as Euler steps, with the comparison table (D16). 11.4 recalls 0.834 and 0.04% |
| Cheap score / no cheap score | 8.6 previews with the Gaussian score | 10.5 owns the stretch count and the bill. 12.2 recaps in at most 150 words, then adds what is new to PPO |
| Forward mix, the noise-guess loss, free labels | 9.1–9.2 | 10.1 contrasts in one paragraph |
| Needed draw, plausibility, the best-guess formula | 9.2 (KE3) | 8.5's D2 previews one weight. 10.3 reuses it with shares u and 1 − u. 11.4's deeper box and 13.3's inline recap cite Section 9.2 |
| DDPM vs DDIM; step count as a knob; determinism | 9.3–9.4 | 10.4 says "the straight road needs fewer"; Field Guide Ch15 for the rest |
| The observation as a side input | 9.5 | 11.1–11.2 generalize it (images, words); 13.3 makes the tag one more side input |
| Straight mix, flow time, arrow, training line | 10.1–10.2 | 11.3, 12.3 and 13.3 recall inline |
| Crossing lines give the averaged arrow (guess − point) ÷ (1 − u) | 10.3 | 13.3 reuses the collision pair |
| Euler step = Ch8's machine; 10 steps in real systems | 10.4 | 11.3 (the action expert runs it) |
| No cheap log-probability: stretches, the bill | 10.5 | 12.2 recap; 13.3 one clause |
| Weighting the regression (preview) | 10.6 (at most 520 words, temperature 1) | 12.3 owns AWR on a flow policy; 13.1 owns AWR's cost |
| Tokens and attention | 11.2 | — |
| Prefix, KV cache, action expert, 10 cheap passes | 11.3 | 13.5 (guidance = two expert passes) recalls |
| Words pick the mode | 11.4 | 13.3 (a tag picks the mode the same way) recalls |
| Success head, value, advantage as outcome − guess, `.detach()`, best-of-N | 11.5 | 12.4 uses the value from the success head; Ch12's DB3 shrinks to a pointer |
| PPO's ratio and clip on the mug | 12.1 | 8.6 and 10.5 at most 2 sentences each |
| Noise against the clip window; push-away; per-step ratio inside a chunk undefined | 12.2 | 13.3 one sentence (push-away) |
| AWR on a flow policy; AWR through the sampler (LeHome's P ∝ e^clip(A,−2,2)) | 12.3 | 10.6 one sentence; Ch10's LeHome box B shrinks to a pointer; Ch13's LeHome box one clause |
| Two loops, asynchronous pool | 12.4 | 13.6 recalls |
| Tagging, counting, the cut, the dial, RECAP | 13.1–13.6 | 9.5 and 11.4 may foreshadow in one clause |
| The LeRobot reversed-time convention | 10.4 (rig box A) | 11.6's rig box B cites Section 10.4 |

### 3.1 Quick reminder boxes (Chapters 1–7 ideas only), placed once each, with varied emphasis

| Idea from Chapters 1–7 | Full re-teach (box) | Later boxes: at most 2–3 sentences, different emphasis, ending in a pointer |
|---|---|---|
| Log-probability and who uses it | Ch8 R1 (8.1) | Ch9 G5 (9.6) shrinks to 2 sentences ("a diffusion policy cannot read it off one line", Section 10.5). Ch10's reminder 1 (10.5) frames "needed per action, every update, with its gradient", in at most 4 sentences. Ch11's reminder 2 (11.3) keeps its word-loss angle |
| PPO's ratio and clip | Ch12 R2 (12.1, with KE1) | Ch8 R4 becomes at most 3 sentences, **no display** ("Section 12.1 works it on the mug"). Ch10's reminder 1 uses one clause |
| SAC's Gaussian picked one hump | Ch8 R2 | — (Ch12 R4 covers the *entropy term*, a different point; it stays) |
| Advantage (and value, Q) | Ch11's reminder 3 (11.5), with Pool A's numbers: 1 − 0.5 = +0.5 | Ch12 R1 and Ch13 G1 shrink to 2 sentences plus "Section 11.5". Ch10's reminder 2 keeps its one advantage clause |
| AWR's weights | Ch10's reminder 2 (10.6), short. The full mechanism is in Section 12.3 (R3 + KE2) | Ch13 G2: at most 3 sentences with 88.1% and 4.0%, plus "Section 12.3" |
| Deleted (no point of use, or gentle-edition material) | | Ch8 R5 (advantage and AWR); Ch9 G1, G2, G3 (become inline), Ch9 G4 (AWR); Ch11's reminder 1 (flow sampling: inline recap of Sections 10.2–10.4); Ch13 G3 (flow policy: inline recap) |

### 3.2 Forward promises, fixed

Each "from" location gets exactly the reference shown.

**From Ch8:**
- D2 (8.5): "Section 9.2 shows how a network learns these guesses; Section 10.3 does it for this
  exact mix." This replaces "Chapter 9 shows how".
- 8.5 main line: "Section 10.4 shows this move is a flow-matching step."
- 8.6: "Section 10.5 counts the cost; Section 12.2 shows why PPO cannot pay it." For AWR, one
  sentence: "Chapter 4 (AWR) needs no log-probability; Section 12.3 returns to it."
- The Ch13 sentence: "Section 13.3".

**From Ch9:**
- 9.1 direction warning: "Section 10.2".
- 9.5 (optional) "this action was good" as a side input: "Section 13.3".
- 9.6: "Section 10.1" (the straight road) and "Section 10.5" (no one-line log-probability).

**From Ch10:**
- 10.4: "Section 11.3" (the action expert runs these ten steps).
- 10.5: "Section 12.2".
- 10.6: "Section 12.3" (weighting), "Section 13.1" (the scores' story), and "Sections 13.3 and 13.5"
  (conditioning; mixing two arrows).

**From Ch11:**
- 11.4: "Section 13.3".
- 11.5: "Section 12.4" (VLA-RL uses this value).
- 11.6: "Section 13.5" (guidance = two expert passes over one cache).

**From Ch12:**
- The end of 12.3: "Section 13.1" (a second way: feed the advantage in as an input).

**From Ch13:** none forward. Go deeper cites Field Guide §13, Field Guide Chapter 14 and Field Guide
Chapter 15.

---

## 4. Per-chapter amendments (numbered; binding)

### Chapter 8, `ch08.md`
1. **Mix and words.** Keep the straight-line mix. "Noise level" stays a word (1 = pure noise, 0 =
   finished), never a symbol. Deeper box D2 writes it as "(1 − noise level) × action + noise level ×
   draw". D2 adds one sentence: "Diffusion (Chapter 9) mixes so that the squares of the two shares add
   to 1; Chapter 10 uses exactly this straight-line mix."
2. **Rename "candidate" to "point"** in the main line, tables, D2, the code comments and every figure.
   Ch10 and Ch13 reuse "point".
3. **â is the edition-wide symbol** for the guess of the finished action. This answers the plan's open
   question: yes. KE3 stays symbolic, with `\text{steps left}`. Its Reading-aloud box instantiates
   +0.30 → +0.225.
4. **Step count in words only.** Never write `K` in text, tables or figures; the script's printouts are
   not text.
5. **Fix the forward promises** as listed in §3.2. Delete "Chapter 9 shows how".
6. **Shrink R4 (PPO's ratio and clip)** to at most 3 sentences and **delete display 4**. Ch8 then has
   3 displays, all key. Section 12.1 owns the ratio on the mug.
7. **Delete R5 (advantages and AWR).** 8.6 gets one sentence instead: "Chapter 4 (AWR) needs no
   log-probability, only a weighted regression; Section 12.3 returns to it."
8. **Cut D3 to the idea, at most 80 words.** "Each step stretches or squeezes a tiny interval; the
   score multiplies the stretches; for a 360-number chunk each stretch is a 360-dimensional volume.
   Section 10.5 counts it on the mug." No stretch table; D18.
9. **Keep the in-mug table** (100 / 52.07 / 18.99 / 7.63 / 3.04 / 0.04%), including the 2-step row.
   This answers the open question. Ch8 is its owner.
10. **Colours** (§5): see the bullets below.
    - The mug band becomes a red tint (`#b04a4a`, opacity 0.08), replacing `#f8efe8` with an orange
      stroke.
    - Demos: left blue, right green (not all green).
    - Noise: orange (not gray). The model's bell: `#333`. The average or a collision: red.
    - Rewrite the colour-code sentence in g08f1's caption to match.
    - g08f5's collision bands become red tint. g08f6's noise axis becomes orange.
    - g08f7's paths are coloured by the side where they land; the straggler +0.05 is red until it
      leaves the band.
11. **The π<sub>0</sub> chunk "50 at 50 Hz"** stays in the papers box only (open question: yes).
12. **Plan defects flagged.**
    - 19 boxes put the 6,500-word cap at risk. Items 6–8 free about 200 words.
    - The "100 ms per call" latency is illustrative (Field Guide §8.3.1). Say "for illustration".
    - No missing core intuition, and no essential cut.

### Chapter 9, `ch09.md`
1. **Keep the diffusion mix.** In 9.1, after KE1, add exactly one sentence: "Section 8.5's machine
   mixed with shares that add to 1; diffusion's shares add to 1 only after squaring. Chapter 10
   returns to the straight line, and Section 10.1 draws both roads."
2. **Ban the word "dial" in Ch9.**
   - ᾱ_k is spoken "alpha-bar, the schedule's number for level k; its square root is the signal share".
   - "The schedule is a dial" becomes "the schedule is a setting".
   - "Re-mix with the dial one notch toward clean" becomes "re-mix one notch cleaner".
   - The symbols line and B.1 change accordingly.
3. **KE3, third line, in words:**
   `\text{needed draw} = \frac{a_k - \text{signal share}\times\text{demo}}{\text{noise share}}`.
   Square roots appear only in KE1. The same line then serves Section 10.3, with signal share u and
   noise share 1 − u.
4. **The sampling start becomes +0.30** (D2), replacing 0.5. Use §1.3's trace (0.30 → 0.24 → 0.2496 →
   0.8347) and its two tables.
   - Call 2's table may be replaced by one sentence pointing to the 0.2 table.
   - Redraw g09f4 with px = 380 + 170 × value:

     | Value | Start 0.30 | 0.24 | 0.2496 | Final 0.8347 | Guess 0 | Guess 0.2208 |
     |---|---|---|---|---|---|---|
     | px | 431.0 | 420.8 | 422.4 | 521.9 | 380.0 | 417.5 |

   - The DDPM row is unchanged: −0.4000 → −0.2214 → −0.8237. Add the sentence that DDPM's first step
     keeps none of the start.
   - The DDIM sweep's endpoint column uses the start +0.30 (§1.3).
5. **Per-level guess shares: exact values** 100%, 97.2%, 51.8%, 0.3% (D12). Say "about half (51.8%)".
   This also removes an accidental clash with Section 8.5's 52.1%.
6. **The two-step diffusion number (52.5%) is Ch9's own.** Cite Section 8.5's 52.1% in at most one
   clause. Do not re-print Ch8's table: Section 10.4 compares them.
7. **9.6's curved road (D17):** use the training pair's diffusion road (−0.500, −0.200, +0.200, +0.820,
   +1.000) against the straight road. At signal share 0.6: +0.20 against +0.40. Drop the draw-0.5
   calc and "peak 1.118". End with "Section 10.1".
8. **Reminders (§3.1).**
   - Delete G1, G2 and G3 as boxes. Each becomes one inline sentence with "Section 8.2" or
     "Section 8.4".
   - Delete G4 (AWR): it has no point of use, and it adds a fourth idea to 9.2.
   - Keep G5 at 2 sentences.
   - This saves about 200 words.
9. **Colours.**
   - The mug band is a red tint at opacity 0.08 everywhere (not 0.10).
   - In g09f2 the right demos are green `#4a8a5c`, not orange.
   - Noise draws are orange dots.
10. **Papers box.** Keep the mapping list (ε ↔ z, √ᾱ_k ↔ signal share, β_k, α_k, σ_k).
    - Add: "this book's level k counts like diffusers' timesteps (higher = noisier); Chapter 10's flow
      time runs the other way."
    - Keep the warning that AWR's β (Chapter 4) and SAC's α (Chapter 6) are unrelated to the schedule.
11. **Training example** (demo +1.0, draw −0.5, noise guess −0.3, loss 0.04): canonical, keep.
12. **Plan defects flagged.**
    - The per-level shares were Monte Carlo (fixed in item 5).
    - Five reminder boxes, three of them gentle-edition recalls (fixed in item 8).
    - The DDPM update equation goes to the papers box. That is a deliberate, justified cut; keep it.
    - The timing "100 ms per call" is illustrative; label it.

### Chapter 10, `ch10.md`
1. **Drop `K`.**
   - KE3 becomes `a^{u+\text{step}} = a^u + \text{step}\times v_\theta(a^u, u, o)`, with the label
     "step = 1 ÷ number of steps" (in TeX, `\div`).
   - D4's stretch becomes `1 + \text{slope}\times\text{step}`.
   - The code listing uses `num_steps`.
   - Symbols line: new `u`, `a^u`, `v_\theta` (3); reused `a`, `z`, `\hat a`, `o`.
2. **KE2 writes the guess as `\hat a`:** `v_\theta \approx \frac{\hat a - a^u}{1-u}`, labelled "the guess
   (Section 9.2's weighted average)". Prose still says "the guess".
3. **10.3 says once** that the six-lines table is Section 9.2's best-guess formula, with signal share u
   = 0.5 and noise share 1 − u = 0.5. It **states the landing of the draw −0.5**: −1.0 on the exact
   path (D4; Ch13 builds on it).
4. **The bill (D11).**
   - Use 360 × 10 = 3,600 per log-probability, and 11 × 3,600 = 39,600 per chunk per PPO update with
     SB3's 10 epochs, "your rover's setting", against 11 formula evaluations.
   - Delete "4 epochs", 18,000, 4,608,000 and 1,280 everywhere: g10f6, F.11, the checkpoint and the
     facts list.
   - Source: SB3 `ppo.py:87` and `rl-rover/train_rover.py` (VFF).
5. **g10f5 (D16).** Keep the left panel (one giant step). Replace the right panel with the table in
   §1.12, as two bar series: straight green, diffusion blue-gray `#9db8d2`.
   - Caption: "Same perfect network, same number of steps: the straight road leaves fewer samples in
     the mug. Numbers from Sections 8.5 and 9.4."
   - Keep the Gaussian's 44.6% as a dashed reference line.
6. **10.5 owns the stretch count (D18).** Present the four stretches (0.7500, 0.8164, 1.3623, 0.3398)
   as new, not as a recall. Section 8.6 only previewed the idea.
7. **10.6 stays a preview** of at most 520 words.
   - Keep temperature 1 ("LeHome's setting") and §1.10's numbers.
   - Label the scores "a critic's scores for the six demos; Section 13.1 tells their story".
   - Keep the AWR reminder box at at most 4 sentences, with no weights table beyond the one line of
     weights. Section 12.3 owns the mechanism.
   - The weight is written `e^{\text{advantage}/\text{temperature}}` in D5 (already words).
8. **LeHome box B (AWR through the sampler)** shrinks to at most 2 sentences pointing to Section 12.3,
   or merges into LeHome box A. Ch12 owns P ∝ e^clip(A,−2,2).
9. **Reminder 1 (10.5):** log-probability, framed as "needed for every action, every update, with its
   gradient", at most 4 sentences. PPO's ratio gets one clause and "Section 12.1".
10. **Colours.**
    - The mug band becomes a red tint, not `#f8efe8`.
    - Demos split blue and green. The bell's sixths and the draws are orange.
    - In g10f4, paths are coloured by landing side.
    - g10f2 keeps its two titles but colours them `#333`, not blue and green, which now mean sides.
11. **Rig box A:** the LeRobot facts are now verified (§1.13). Keep the file:line sources in a comment.
12. **Answers to the open questions.**
    - `z` is introduced in Ch8; reuse it.
    - `K` is dropped.
    - Temperature 1 is kept.
    - Ch13 already follows Ch10's line.
    - Ch8 keeps the machine in its main line; Ch10 owns the stretches.
    - Field Guide §10.5's orientation issue goes to the editor (concern C2).
13. **Plan defects flagged.**
    - The epoch count (fixed in item 4).
    - g10f5 duplicated Section 8.5 (fixed in item 5).
    - LeHome box B duplicated Ch12 (fixed in item 8).
    - Symbol count overstated (now 3).
    - No missing intuition.

### Chapter 11, `ch11.md`
1. **L_flow example: use Section 10.2's line** with the words "go around the right of the mug" (§1.8).
   - L_flow = (1.1 − 1.5)² = 0.16. L_text = 0.511.
   - L_post = 0.511 + 1.600 = 2.111; actions 75.8%. Without the 10, about 24%.
   - Delete the old example (−1.0, noise +0.30, output −1.0, 0.09).
   - F.2's drafter note becomes: a perfect "right" network outputs 1.47 at that point; an
     instruction-blind one outputs 0.41 (Section 10.3).
2. **Success head (§1.8).**
   - The guess is **0.5**: "the policy currently clears the mug on 3 of 6 attempts (Section 12.3's
     attempts)". The 0.554 is withdrawn.
   - Candidates are **−1.0 and −0.5**, both Pool A attempts. The chunk-head targets are +0.5 and −0.5,
     which are Ch12's advantages: say so.
   - Chunk head 0.2: MSE 0.09; slopes −0.60; the loss is zero at a guess of 0.8.
   - KE3: 0.160 + 0.035 + 0.009 = 0.204, actions about 78%. With all weights 1: 0.943, actions 17%.
3. **Population numbers: exact.** With no instruction, 50% left, 50% right, 0.04% in the mug (Section
   8.5). With "left", 100% left. Delete the 20,000-draw Monte Carlo figures.
4. **g11f5 re-oriented (§5).**
   - Flow time on x (0 at the left, 1 at the right) and the action on y (positive up), with the mug
     band as a horizontal red strip.
   - Right demos green (not gray). The demos the instruction rules out are drawn at opacity 0.3.
   - The no-instruction path is green (it lands right); the "left" path is blue.
   - Recompute the coordinates with x = 80 + 520 × u and y = 160 − 80 × a from §1.8 and the plan's
     table.
5. **Vocabulary.** The F.3 table columns become "point | arrow | next point" (not position and
   velocity). Say "arrow (velocity)" once.
6. **Capital V vs Chapter 10's v:** one clause in 11.2. Never write V for a value function. Never write
   K = 10: K is keys only, edition-wide.
7. **Reminder 1 (flow sampling) becomes an inline recap** of at most 4 sentences, ending "(Sections
   10.2–10.4)". Reminder 3 (value, Q, advantage) is the edition's full re-teach of the advantage: add
   Pool A's numbers ("cleared: 1 − 0.5 = +0.5; hit the mug: 0 − 0.5 = −0.5").
8. **Rig box B:** the line numbers are verified (§1.13); keep them.
9. **Forward references** as in §3.2.
10. **Plan defects flagged.**
    - About 6,220 words is within 300 of the cap. If over, cut the second attention query (1.5, 1.0)
      cache illustration first, then trim 11.6.
    - The FLOP model's parameter counts (0.4B vision, 2B trunk, 0.3B expert) are rough. Say "roughly"
      and keep "about 5%" (not 5.1%).
    - The L_flow and success-head inconsistencies are fixed in items 1–2.

### Chapter 12, `ch12.md`
1. **Remove β from TeX.** KE2 becomes `w = e^{A/\text{temperature}}`. The symbols line lists
   `\pi_\text{old}(a)`, `\pi_\text{new}(a)`, `\rho`, `A`, `w` (5). The papers box keeps "AWR papers
   write the temperature as β (not Chapter 9's schedule)".
2. **"Dial" becomes "knob"** in I3, the 12.3 beats, g12f6's title and caption, and RA2.
3. **The flow step moves to flow time 0.5** (§1.7) in P7, KE3's mug line, RA3, Calc 5 and the
   checkpoint.
   - +0.8: point 0.15, line's arrow 1.3, output 1.0, weighted 0.2446, slope −1.631.
   - +0.4: point −0.05, line's arrow 0.9, output 0.6, weighted 0.0331, slope −0.221.
   - Add: "the same draw and flow time as Section 10.2's line; only the attempt differs."
   - Delete "the same draw as Field Guide §10.4.1".
4. **Vocabulary (D10).** "Blend" becomes "point"; "the network's guess (of the direction)" becomes
   "the network's output" or "the arrow"; "true direction" becomes "the line's arrow".
5. **The bill (D11):** 10 calls to sample; 3,600 per log-probability; 39,600 per chunk per update
   against 11. Update g12f3, calc 3, facts item 4 and checkpoint item 2 (3,600 stays).
6. **12.2, failure 1: at most 150 words**, recapping Section 10.5. Then the two PPO-specific points:
   noise against the window (0.497–2.014 against 0.8–1.2) and push-away (owner).
7. **Drop F.2 block 9** (the alternate pool). Keep Pool A, and name it "six attempts on the arm" in
   12.3's first paragraph (D5).
8. **R1 (advantage):** 2 sentences plus "Section 11.5". DB3 shrinks to at most 80 words: "the success
   head of Section 11.5 gives the 0.5; LeHome damps it by 0.5 (lehome-digest l.68)".
9. **Fix the placeholders.**
   - RA3's "Section 10.x" becomes "Section 10.2".
   - L's "Ch10's core intuition" becomes "Section 10.5".
   - The LeHome pitfall line "the diversity knob is the sampling temperature at inference" gets
     "Section 10.4".
10. **Colours.**
    - The mug band `#fbeeee` becomes `#b04a4a` at opacity 0.08.
    - Pool A figures colour by **outcome**: success green, failure red. State this in g12f1's caption.
11. **End of 12.3:** one-sentence foreshadow pointing to "Section 13.1" (already planned; keep it).
12. **Plan defects flagged.**
    - Six symbols listed (now 5).
    - Flow time inconsistent with Ch10 (fixed).
    - Epoch count (fixed).
    - Otherwise sound: facts are traced to digests, and every number reproduces [U5].

### Chapter 13, `ch13.md`
1. **Pools.** Pool B is confirmed (D5). 13.1's bridge sentence stays.
2. **G2 (AWR's weights): at most 3 sentences**, ending "Section 12.3 worked it on the arm's attempts:
   88.1% to the successes, 4.0% to each failure."
   - In 13.1's "tunable" bullet, write: "At temperature 1, the setting of Section 10.6 and of LeHome,
     the top share is 52.4%."
3. **G1 (advantage): 2 sentences** plus "Section 11.5".
4. **G3 (flow policy) becomes an inline recap paragraph** of at most 4 sentences, ending "(Sections
   10.2–10.4)". Quick reminder boxes are for Chapters 1–7 only (D13).
5. **Fix the references.**
   - "Section 10.6 of this edition" (no cheap probability) becomes "Section 10.5".
   - "Chapter 10's shortcut" becomes "Section 10.4".
   - "Gentle Ch10 §4 did one such average" becomes "Section 10.3".
   - Push-away (13.3 beat 2) becomes one sentence plus "Section 12.2".
6. **Symbols line:** "v, the network's arrow (Chapter 10's v_θ)". The rest is unchanged.
7. **Dial numbers (§1.9):** g = 2 gives 92.4%; g = 3 gives "about 98%" (98.4%); g = 7 puts 95.7% on
   +1.2.
8. **Colours.**
   - The tag colours (green good, orange not good, blue no tag) are allowed as the chapter's stated
     override in g13f1's caption.
   - The mug band is at opacity 0.08 in every figure, including g13f2 (was 0.10).
9. **LeHome box:** "AWR through the sampler" becomes one clause plus "Section 12.3".
10. **Echo (optional, one sentence in 13.3):** "The tag sends −0.5 to +0.8, the landing Section 10.6's
    weighting also produced, by a different route."
11. **Plan defects flagged.**
    - Wrong section numbers (fixed in item 5).
    - A gentle-edition recall sat in a reminder box (fixed in item 4).
    - Otherwise sound: every number reproduces [U6], the budgets fit, and the core intuitions are
      complete.

---

## 5. Figure conventions (binding, edition-wide)

**Palette** (matches the cover in `frontmatter.html`):

| Meaning | Stroke | Fill |
|---|---|---|
| Left swings / left demos / paths landing left | `#4878a8` | `#eaf1f8` |
| Right swings / right demos / paths landing right | `#4a8a5c` | `#ecf5ee` |
| Noise: draws, the noise bell, noise bands | `#b0703a` | `#f8efe8` |
| The average, a collision, a path ending inside the band, warnings | `#b04a4a` | — |
| Mug band on an action axis | none (optional dashed `#b04a4a`) | `#b04a4a`, `fill-opacity="0.08"` |
| A policy's density curve (the Gaussian bell) | `#333`, width 1.5 | none; in-mug mass `#b04a4a` at opacity 0.22 |
| Neutral flows (cover style), comparison series | `#9db8d2` | — |
| Axes, ticks, annotations | `#666` | — |
| Titles | `#333`, 12 bold | — |

**Chapter overrides.** These must be stated in the chapter's first caption:
- Ch12's pool figures: green = success, red = failure.
- Ch13: green = tagged good, orange = not good, blue = no tag.

**The mug band label.** "mug" in `#b04a4a`, size 10–11, placed inside the band near the top or end.

**Axes.**
- The action axis shows −1.6 to +1.6 for demo and landing figures, and −2.5 to +2.5 for bells and
  noisy values.
- Ticks at −1.2, −0.6, 0, +0.6, +1.2 (add ±2 on wide axes). The band edges must be visible ticks.

**Path figures** (trajectories over steps or flow time):
- x = step or flow time, with noise at the left and the finished action at the right.
- y = the action, positive up.
- Coarse-step paths: solid, width 2, with vertex dots of radius 4.
- Exact or many-step paths: dashed "4 3", width 1.2, opacity 0.6.
- Colour each path by its landing side.
- Applies to g08f7, g10f3, g10f4, g11f5 (re-oriented) and g13f4.

**Stacked-number-line figures** (one horizontal action axis per stage, like g09f4 and g08f6): the
noisiest stage at the top.

**Demo markers.** Circles of radius 5 filled with their side colour. Demos excluded by an instruction or
a tag are drawn at opacity 0.3, never in gray.

**Noise draws.** Orange dots of radius 4, labelled like "draw +0.30" in orange, size 10.

**Mechanics** (from GENTLE.md and the checker):
- ids are prefixed `gNNf<n>`, and markers are `gNNf<n>arr`;
- viewBox width ≤ 700; height ≤ 320 (STYLE), never over 420 (checker);
- `font-family="Noto Sans"`, sizes 10–13, `rx="6"`;
- captions of 2–3 sentences;
- no colour inside TeX.

---

## 6. Cross-reference list (Section N.x between gentle chapters)

Write each one exactly as "Section N.x". Read "→" as "cites".

| From | To | Purpose |
|---|---|---|
| 8.5 (D2) | 9.2, 10.3 | where the guesses come from |
| 8.5 | 10.4 | the move is an Euler step |
| 8.6 | 10.5, 12.2 | the cost; why PPO cannot pay it |
| 8.6 | 12.3 | AWR needs no log-probability |
| 8.x (one sentence) | 13.3 | ask for "good" chunks |
| 9.1 | 8.4 | the draw z (inline recall) |
| 9.1 | 8.5 | the straight-line mix, contrasted |
| 9.1 | 10.2 | flow time runs the other way |
| 9.2 | 8.2 | squared error picks the average |
| 9.3 | 8.5 | the same draw +0.30 |
| 9.4 | 8.5 | 52.1% at two steps (one clause) |
| 9.5 | 8.3 | chunks |
| 9.5 (optional) | 13.3 | the tag as a side input |
| 9.6 | 8.6 | log-probability |
| 9.6 | 10.1, 10.5 | the straight road; the cost |
| 10.1 | 9.1 | the diffusion road's numbers −0.20, +0.20, +0.82 |
| 10.2 | 8.4, 8.5 | the draw; noise level = 1 − flow time |
| 10.3 | 8.2 | squared error, now for arrows |
| 10.3 | 9.2 | needed draw, plausibility, the best-guess formula |
| 10.4 | 8.5 | the machine and the in-mug table |
| 10.4 | 9.4 | the diffusion sweep for g10f5 |
| 10.4 | 9.5 | the observation as a side input |
| 10.4 | 11.3 | the action expert runs these steps |
| 10.5 | 8.6 | the Gaussian's cheap score |
| 10.5 | 12.1, 12.2 | PPO's ratio; why it cannot be fed |
| 10.6 | 12.3, 13.1, 13.3, 13.5 | weighting; the scores' story; conditioning; two arrows |
| 11.3 | 8.3 | chunks |
| 11.3 | 10.2, 10.4 | the loss (L_flow); ten steps |
| 11.4 | 8.5 | +0.834 and 0.04% |
| 11.4 | 9.2 | the plausibility-weighted guess (deeper box) |
| 11.4 | 13.3 | a tag picks the mode like a word |
| 11.5 | 12.3, 12.4 | Pool A; VLA-RL uses this value |
| 11.6 | 10.4 | the reversed-time convention (rig box) |
| 11.6 | 13.5 | guidance = two expert passes over one cache |
| 12.1 | 8.2 | the Gaussian fit 0.0 / 1.0132 |
| 12.1 | 11.5 | the usual outcome 0.5, advantage ±0.5 |
| 12.2 | 8.3 | chunks |
| 12.2 | 10.5 | the 3,600 bill |
| 12.3 | 10.2 | the training line (same draw and flow time) |
| 12.3 | 13.1 | a second way: the advantage as an input |
| 12.4 | 11.5 | value from the success head |
| 12.4 (pitfall) | 10.4 | the sampling temperature at inference |
| 13.1 | 10.6 | temperature 1, 52.4% |
| 13.1 | 11.5 | the advantage |
| 13.1 | 12.3 | AWR through the sampler; 88.1% and 4.0% |
| 13.3 | 8.2 | 44.6% for the Gaussian asked for good |
| 13.3 | 9.2 | the guess is a weighted average |
| 13.3 | 10.2, 10.3, 10.4 | the training line; the collision pair and the −0.5 landing; the shortcut |
| 13.3 | 10.5 | no cheap probability |
| 13.3 | 11.4 | words pick the mode |
| 13.3 | 12.2 | push-away |
| 13.5 | 11.3 | the shared prefix makes the second pass cheap |
| 13.6 | 11.3, 12.4 | the π<sub>0.5</sub> design; the loop |

---

## 7. Concerns for the editor (not binding on drafters)

- **C1.** Field Guide §10.6.1 says "PPO's standard 4 epochs". SB3's default (Lucas's rover) is 10.
  The gentle edition now uses 10. Consider correcting the Field Guide so the two editions agree.
- **C2.** The Ch10 planner reports an orientation inconsistency in Field Guide §10.5: the text says
  "opposite orientation" but quotes the same interpolant. The LeRobot code really does run from noise
  at 1 to the action at 0 (§1.13).
- **C3.** The LeRobot file facts (§1.13) are verified but not yet in `hil-serl-rig-digest.md`. Add them
  so later passes have one source.
- **C4.** Pool B's scores are toy numbers (the full Ch13's six values mapped onto the demos). Ch10 and
  Ch13 must call them "a critic's scores", never measurements.
- **C5.** Ch12's PPO example uses the Gaussian, which clears 55.4%, while the shared critic's usual
  outcome is 0.5. Keep Ch12's risk-3 sentence: one critic, two update rules.
- **C6.** Word-count risk: Ch8 (19 boxes) and Ch11 (about 6,220 words). Run `check_gentle.py` early.
  Cut the boxes this file marks first.
- **C7.** `check_gentle.py` cannot check consistency across chapters. For the coherence pass, grep the
  drafts for: `candidate`, `blend`, `dial` (outside ch13), `\beta`, `K =`, `0.554`, `18,000`, `4 epochs`,
  `52.1%` (outside ch08), `0.03%`, `flow time 0.3`, `#f8efe8` used as a mug band, `#fbeeee`.

---

## Appendix A. `plans/unified_numbers.py` (as run, 2026-12-14)

```python
#!/usr/bin/env python3
"""UNIFIED.md canonical numbers for the gentle edition (Chapters 8-13), recomputed in one place.
Run: python3 textbook/gentle/plans/unified_numbers.py      (numpy + stdlib, about 1 minute)

Every number that more than one chapter uses is printed here, plus every number UNIFIED.md
changes. Section labels U0..U12 are the labels UNIFIED.md cites.

Two mixes, both binding:
  * straight-line mix (Ch8, Ch10, Ch11, Ch12, Ch13):  point = (1 - u) z + u a,  u = flow time
    (Ch8 says "noise level" = 1 - u, in words only).  A perfect network's arrow = (guess - point)/(1 - u).
  * diffusion (variance-preserving) mix (Ch9 only):   noisy = signal * a + noise * z, signal^2 + noise^2 = 1.
In both, a demo's "needed draw" = (point - signal share x demo) / noise share and its
"plausibility" = exp(-needed draw^2 / 2); the guess is the plausibility-weighted demo average.
"""
import math
from math import erf, sqrt, exp, log, pi
from statistics import NormalDist
from decimal import Decimal, ROUND_HALF_UP
import numpy as np

D = np.array([-1.2, -1.0, -0.8, 0.8, 1.0, 1.2])            # canonical six demos (GENTLE.md)
LEFT, RIGHT = D[:3], D[3:]
ND = NormalDist()
Phi = ND.cdf
phi = lambda z: exp(-z * z / 2) / sqrt(2 * pi)
q4 = lambda v: Decimal(str(v)).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
hr = lambda t: print("\n== " + t)

# ---------------------------------------------------------------- straight-line perfect network
def post(x, u, S=D, prior=None):
    """weights of the demos in S for a point x at flow time u (u=0: prior or equal)."""
    S = np.asarray(S, float)
    lp = np.log(prior) if prior is not None else np.zeros(len(S))
    if u == 0:
        w = np.exp(lp - lp.max()); return w / w.sum()
    nd = (x - u * S) / (1 - u)
    lw = -nd * nd / 2 + lp; w = np.exp(lw - lw.max()); return w / w.sum()

def guess(x, u, S=D, prior=None): return float(post(x, u, S, prior) @ np.asarray(S, float))
def arrow(x, u, S=D, prior=None): return (guess(x, u, S, prior) - x) / (1 - u)

def v_vec(x, u, S, prior=None):
    S = np.asarray(S, float)
    lp = np.log(prior) if prior is not None else np.zeros(len(S))
    if u == 0:
        w = np.exp(lp - lp.max()); w /= w.sum(); return (w @ S) - x
    nd = (x[:, None] - u * S[None, :]) / (1 - u)
    lw = -nd * nd / 2 + lp[None, :]; lw -= lw.max(1, keepdims=True); w = np.exp(lw); w /= w.sum(1, keepdims=True)
    return ((w * S[None, :]).sum(1) - x) / (1 - u)

def run(z, steps, S=D, prior=None, g=None, S_good=None):
    """Euler steps. g=None: plain flow on S. g given: guided v_none + g (v_good - v_none)."""
    x = np.atleast_1d(np.asarray(z, float)).copy()
    for k in range(steps):
        u = k / steps
        if g is None: v = v_vec(x, u, S, prior)
        else:
            vn = v_vec(x, u, D); vg = v_vec(x, u, S_good); v = vn + g * (vg - vn)
        x = x + v / steps
    return x if x.size > 1 else float(x[0])

def zcross(steps, level, **kw):          # 1-D map draw -> landing is increasing; bisection
    lo, hi = -7.0, 7.0
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if run(mid, steps, **kw) < level else (lo, mid)
    return (lo + hi) / 2

QZ = np.array([ND.inv_cdf((i + 0.5) / 4000) for i in range(4000)])   # deterministic quantile draws

# ================================================================ U0 canonical
hr("U0. Canonical mug (GENTLE.md)")
var = float(((D - D.mean()) ** 2).mean()); sd = sqrt(var)
print(f"demos {[float(v) for v in D]}; mean {abs(D.mean()):.4f}; variance 6.16/6 = {var:.4f}; sd {sd:.4f}")
print(f"in mug: 2*Phi({0.6/sd:.4f}) - 1 = 2*{Phi(0.6/sd):.4f} - 1 = {2*Phi(0.6/sd)-1:.5f} -> 44.6%; clears {1-(2*Phi(0.6/sd)-1):.4f}")

# ================================================================ U1 Chapter 8
hr("U1. Chapter 8: refinement machine on the straight-line mix (guess, move 1/steps-left of the gap)")
for z0 in (0.30, -0.40):
    x = z0; line = []
    for k in range(4):
        u = k / 4; g_ = guess(x, u); w = post(x, u); left = 4 - k
        xn = x + (g_ - x) / left
        line.append(f"s{k+1}: at {x:+.4f} guess {g_:+.4f} right-share {100*w[3:].sum():.1f}% -> {xn:+.4f}")
        x = xn
    print(f"draw {z0:+.2f}, 4 steps: " + " | ".join(line))
print(f"draw +0.30: 10 steps -> {run(0.30,10):+.4f}; exact path (2000 steps) -> {run(0.30,2000):+.4f}")
print("in-mug share by number of steps (exact, via the draw threshold):")
STRAIGHT = {}
for K in (2, 3, 4, 5, 10):
    zc = zcross(K, 0.6); STRAIGHT[K] = 100 * (2 * Phi(zc) - 1)
    print(f"   {K:2d} steps: |draw| < {zc:.4f} -> {STRAIGHT[K]:.2f}%")
STRAIGHT[1] = 100.0
for a in (1.0, 0.0):
    w_ = a / sd; lp = -0.5 * w_ * w_ - log(sd) - 0.5 * log(2 * pi)
    print(f"Gaussian score at a = {a}: log-density {lp:.3f}, density {exp(lp):.3f}")

# ================================================================ U2 Chapter 9
hr("U2. Chapter 9: diffusion (variance-preserving) mix")
LEVELS = {"pure": (0.0, 1.0), "heavy": (0.28, 0.96), "medium": (0.6, 0.8), "light": (0.96, 0.28)}
def vp_guess(x, s, n, S=D):
    d = (x - s * S) / n; p = np.exp(-d * d / 2); return float((p * S).sum() / p.sum())
for nm, (s, n) in LEVELS.items():
    if nm != "pure": print(f"   {nm:6s}: {s}*1.0 + {n}*(-0.5) = {s - 0.5*n:+.3f}")
x, s, n = 0.2, 0.6, 0.8
d = (x - s * D) / n; p = np.exp(-d * d / 2)
print("   training example at medium: noisy 0.2, label -0.5, output -0.3, loss", round((-0.5 + 0.3) ** 2, 4))
print("   plausibilities at 0.2/medium:", " ".join(f"{v:.4f}" for v in p), f"sum {p.sum():.4f}; guess {float((p*D).sum()/p.sum()):+.4f}")
# exact share of best guesses inside the mug at each level (quadrature over the noisy input)
xg = np.linspace(-6, 6, 60001)
for nm, (s, n) in LEVELS.items():
    if s == 0: print(f"   {nm:6s}: guess always 0.0 -> 100.0% inside the mug"); continue
    dens = sum(np.exp(-((xg - s * a) / n) ** 2 / 2) / n for a in D); dens /= dens.sum()
    dd = (xg[:, None] - s * D[None, :]) / n; pp = np.exp(-dd * dd / 2); gg = (pp * D).sum(1) / pp.sum(1)
    print(f"   {nm:6s}: share of best guesses inside the mug (exact) {100*float((dens*(np.abs(gg)<0.6)).sum()):.1f}%")
def toy_trace(x, fresh=None):
    path = [(0.0, 1.0), (0.6, 0.8), (0.96, 0.28), (1.0, 0.0)]; rows = []
    for i, ((s, n), (s2, n2)) in enumerate(zip(path[:-1], path[1:])):
        g_ = vp_guess(x, s, n); e = (x - s * g_) / n
        if fresh is None or n2 == 0: x2 = s2 * g_ + n2 * e
        else:
            r = 0.0 if s == 0 else (n2 / s2) / (n / s)
            x2 = s2 * g_ + n2 * r * e + n2 * sqrt(1 - r * r) * fresh[i]
        rows.append((x, g_, e, x2)); x = x2
    return x, rows
for xx, (s, n), lab in ((0.24, (0.6, 0.8), "medium"), (0.2496, (0.96, 0.28), "light")):
    d = (xx - s * D) / n; p = np.exp(-d * d / 2)
    print(f"   table at {xx} ({lab}): needed draws " + " ".join(f"{v:+.3f}" for v in d) + " | plausibilities " +
          " ".join(f"{v:.4f}" for v in p) + f" | sum {p.sum():.4f}; right share {p[3:].sum()/p.sum():.4f}; guess {float((p*D).sum()/p.sum()):+.4f}")
for st in (0.30, 0.5):
    out, rows = toy_trace(st)
    print(f"   three-call trace from {st:+.2f} (pure->medium->light->clean): " +
          " | ".join(f"at {a:+.4f} guess {g_:+.4f} implied noise {e:+.4f} -> {b:+.4f}" for a, g_, e, b in rows))
    outp, rowsp = toy_trace(st, fresh=[-0.5, 0.5])
    print(f"      DDPM with fresh draws (-0.5, +0.5) from {st:+.2f}: " + " -> ".join(f"{a:+.4f}" for a, *_ in rowsp) + f" -> {outp:+.4f}")
print(f"   second start -0.4 -> {toy_trace(-0.4)[0]:+.4f}")
zz = np.linspace(-0.6, 0.6, 24001); oo = np.array([toy_trace(float(z))[0] for z in zz])
print(f"   three-call trace: starts with |start| < {zz[np.abs(oo) < 0.6].max():.3f} still end in the mug")
def cos_abar(t): return math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2
betas = np.array([min(1 - cos_abar((i + 1) / 100) / cos_abar(i / 100), 0.999) for i in range(100)])
ABAR = np.concatenate([[1.0], np.cumprod(1 - betas)])
def ddim(z, K):
    x = np.array(z, float); lv = [round(100 - i * 100 / K) for i in range(K)] + [0]
    for k, k2 in zip(lv[:-1], lv[1:]):
        s, n = sqrt(ABAR[k]), sqrt(1 - ABAR[k]); s2, n2 = sqrt(ABAR[k2]), sqrt(1 - ABAR[k2])
        dd = (x[:, None] - s * D[None, :]) / n; lp = -dd * dd / 2; lp -= lp.max(1, keepdims=True); pp = np.exp(lp)
        g_ = (pp * D).sum(1) / pp.sum(1); e = (x - s * g_) / n; x = s2 * g_ + n2 * e
    return x
print(f"   cosine-100 level 50: alpha-bar {ABAR[50]:.4f}; signal {sqrt(ABAR[50]):.4f}; noise {sqrt(1-ABAR[50]):.4f}")
zg = np.linspace(-6, 6, 120001); wz = np.exp(-zg ** 2 / 2); wz /= wz.sum()
DIFF = {}
for K in (1, 2, 3, 4, 5, 10, 20):
    o = ddim(zg, K); DIFF[K] = 100 * float((wz * (np.abs(o) < 0.6)).sum())
    print(f"   DDIM {K:2d} steps: in mug {DIFF[K]:6.2f}% | start 0.5 -> {ddim([0.5],K)[0]:+.4f} | start 0.30 -> {ddim([0.30],K)[0]:+.4f}")
print("   the diffusion road of the training pair (draw -0.5, demo +1.0) vs a straight road, by signal share:")
for s in (0.0, 0.28, 0.6, 0.96, 1.0):
    print(f"      signal share {s:.2f}: diffusion road {s - 0.5*sqrt(1-s*s):+.3f} | straight road {-0.5 + 1.5*s:+.3f}")

# ================================================================ U3 Chapter 10
hr("U3. Chapter 10: the canonical training line and the six lines through its midpoint")
for u in (0, 0.25, 0.5, 0.75, 1.0):
    print(f"   flow time {u:.2f}: point {(1-u)*-0.5 + u*1.0:+.3f}")
print(f"   training step at flow time 0.5: point 0.25, target 1.5, output 1.1 -> loss {(1.1-1.5)**2:.2f}, slope {2*(1.1-1.5):+.2f}")
nd = (0.25 - 0.5 * D) / 0.5; pl = np.exp(-nd * nd / 2)
print("   six lines through 0.25 at u 0.5: needed draws", " ".join(f"{v:+.2f}" for v in nd),
      "| plausibilities", " ".join(f"{v:.4f}" for v in pl), f"| sum {pl.sum():.4f}")
print(f"   averaged arrow {arrow(0.25,0.5):+.4f}; guess {guess(0.25,0.5):+.4f}; right share {post(0.25,0.5)[3:].sum():.4f}")
print("   exact landings (2000 steps):", " ".join(f"{z:+.2f}->{run(z,2000):+.3f}" for z in (-1.8,-1.2,-0.7,-0.5,-0.25,0.3,0.7,1.2,1.8)))
print("   sixth boundaries:", [round(ND.inv_cdf(k / 6), 4) for k in range(1, 6)])
x = 0.30; prod = 1.0; lsum = 0.0
for k in range(4):
    u = k / 4; e = 1e-6; sl = (arrow(x + e, u) - arrow(x - e, u)) / (2 * e); st = 1 + sl / 4
    print(f"   +0.30 step {k+1}: at {x:+.4f} arrow {arrow(x,u):+.4f} slope {sl:+.4f} stretch {st:.4f}")
    prod *= st; lsum += log(st); x += arrow(x, u) / 4
print(f"   lands {x:+.4f}; total stretch {prod:.4f}; density {phi(0.3)/prod:.4f}; log-density {log(phi(0.3))-lsum:+.4f}")
print(f"   draw -0.5, four steps -> {run(-0.5,4):+.4f}; exact -> {run(-0.5,2000):+.4f}")
print("   straight road vs diffusion road, share of samples ending in the mug (perfect network):")
for K in (1, 2, 3, 4, 5, 10):
    print(f"      {K:2d} steps: straight {STRAIGHT[K]:6.2f}%   diffusion (cosine, DDIM) {DIFF[K]:6.2f}%")
hr("U3b. The log-probability bill (one LeHome chunk), with SB3's default 10 epochs")
n = 30 * 12; lp = n * 10; ep = 10
print(f"   {n} numbers x 10 steps = {lp:,} backward passes per log-probability")
print(f"   PPO: once when collected + once per epoch = {1+ep} per chunk per update -> {(1+ep)*lp:,} passes; a Gaussian: {1+ep} formula evaluations")
print(f"   sampling one chunk: 10 network calls")
hr("U3c. Weighted regression preview (10.6): critic scores of the six demos, temperature 1 (LeHome's)")
A_B = np.array([-0.9, -0.2, 0.1, 0.6, 1.8, 0.3]); W1 = np.exp(A_B / 1.0)
print("   weights", " ".join(f"{v:.2f}" for v in W1), f"sum {W1.sum():.2f}; shares", " ".join(f"{100*v:.1f}%" for v in W1 / W1.sum()),
      f"; right {100*W1[3:].sum()/W1.sum():.1f}%")
print(f"   weighted flow right share (exact) {100*(1-Phi(zcross(2000,0.0,prior=W1))):.1f}%")
for z in (-0.5, 0.30):
    print(f"   draw {z:+.2f}: unweighted -> {run(z,2000):+.3f}; weighted -> {run(z,2000,prior=W1):+.3f}")

# ================================================================ U4 Chapter 11
hr("U4. Chapter 11: words pick the mode; pi0.5 loss and heads on the canonical line")
for lab, S in (("no instruction", D), ("'left'", LEFT)):
    print(f"   +0.30, ten steps, {lab}: first arrow {arrow(0.30,0.0,S):+.2f}; lands {run(0.30,10,S):+.4f}; exact {run(0.30,2000,S):+.4f}")
zl = zcross(10, -0.6); zr = zcross(10, 0.6); z0 = zcross(10, 0.0)
print(f"   ten steps, no instruction (exact): left {100*Phi(zl):.2f}%  in mug {100*(Phi(zr)-Phi(zl)):.2f}%  right {100*(1-Phi(zr)):.2f}%")
print(f"   ten steps, 'left': every draw lands left of the mug: max landing {run(7.0,10,LEFT):+.3f}")
print(f"   perfect arrows at point 0.25, u 0.5: none {arrow(0.25,0.5):+.4f}; 'right' {arrow(0.25,0.5,RIGHT):+.4f}")
Lflow = (1.1 - 1.5) ** 2; Ltext = -log(0.6)
print(f"   L_flow (Section 10.2's line, 'go around the right of the mug') = {Lflow:.2f}; L_text = -ln 0.6 = {Ltext:.3f}")
print(f"   L_post = {Ltext:.3f} + 10 x {Lflow:.2f} = {Ltext+10*Lflow:.3f}; actions' share {100*10*Lflow/(Ltext+10*Lflow):.1f}%"
      f" (without the 10: {Ltext+Lflow:.3f}, {100*Lflow/(Ltext+Lflow):.1f}%)")
ps = 0.5; bce = -log(ps); out = 0.2; mse = (out - (1 - ps)) ** 2
print(f"   success head guess {ps} (Pool A: 3 of 6 attempts clear); targets: clears 1 - 0.5 = +0.5, hits 0 - 0.5 = -0.5")
print(f"   BCE(clear) = -ln 0.5 = {bce:.3f}; chunk head says {out} for -1.0 -> MSE ({out} - 0.5)^2 = {mse:.2f}")
print(f"   without detach: slope wrt success guess 2({out} - 1 + {ps}) = {2*(out-1+ps):+.2f}; loss zero at guess {1-out:.1f}")
print(f"   with detach: slope wrt chunk output 2({out} - 0.5) = {2*(out-0.5):+.2f}")
tot = Lflow + 0.05 * bce + 0.1 * mse; tot1 = Lflow + bce + mse
print(f"   heads loss: {Lflow:.2f} + 0.05 x {bce:.3f} + 0.1 x {mse:.2f} = {Lflow:.3f} + {0.05*bce:.3f} + {0.1*mse:.3f} = {tot:.3f}; actions {100*Lflow/tot:.1f}%")
print(f"   all weights 1: {Lflow:.2f} + {bce:.3f} + {mse:.2f} = {tot1:.3f}; actions {100*Lflow/tot1:.1f}%")

# ================================================================ U5 Chapter 12 (Pool A)
hr("U5. Chapter 12: Pool A, 'six attempts on the arm' (success = clears the band, |a| >= 0.6)")
PA = np.array([-1.0, -0.5, 0.2, 0.4, 0.8, 1.0]); R = (np.abs(PA) >= 0.6).astype(float)
base = R.mean(); AA = R - base
print(f"   attempts {[float(v) for v in PA]}; rewards {[int(v) for v in R]}; usual outcome {base}; advantages {[float(v) for v in AA]}")
for T in (math.inf, 2, 1, 0.5, 0.25):
    w = np.ones(6) if T == math.inf else np.exp(AA / T); sh = w / w.sum()
    print(f"   temperature {T}: weights succ {w[0]:.4f} fail {w[1]:.4f}; share each succ {100*sh[0]:.2f}% each fail {100*sh[1]:.2f}%; successes {100*sh[R==1].sum():.1f}%")
w = np.exp(AA / 0.5); sh = w / w.sum()
print(f"   temperature 0.5: sum {w.sum():.4f}; 1,000 draws -> {1000*sh[0]:.0f} per success, {1000*sh[1]:.0f} per failure; loudness ratio {w[0]/w[1]:.3f}")
def bell(a, m): return exp(-(a - m) ** 2 / (2 * var)) / (sd * sqrt(2 * pi))
h = [bell(0.8, m) for m in (0.0, 0.2, 0.4)]
print(f"   PPO on a = +0.8 (advantage +0.5), sd {sd:.4f}: heights {h[0]:.4f} {h[1]:.4f} {h[2]:.4f}; ratios {h[1]/h[0]:.3f} {h[2]/h[0]:.3f}")
print(f"   scores: step 1 min({0.5*h[1]/h[0]:.3f}, {0.5*min(h[1]/h[0],1.2):.3f}); step 2 min({0.5*h[2]/h[0]:.3f}, {0.5*1.2:.3f})")
lo, hi = 0.0, 0.4
for _ in range(80):
    mid = (lo + hi) / 2; lo, hi = (mid, hi) if bell(0.8, mid) / h[0] < 1.2 else (lo, mid)
print(f"   ratio reaches 1.2 at mean {lo:.4f}; log-heights {log(h[0]):.4f} {log(h[1]):.4f} diff {log(h[1])-log(h[0]):.4f}")
print(f"   log wobble +-0.7 -> ratio {exp(-0.7):.3f} to {exp(0.7):.3f}; span / window = {(exp(0.7)-exp(-0.7))/0.4:.1f}x")
print(f"   LeHome sampler cap e^4 = {exp(4):.2f}; 40 min / 30 s = {40*60//30} episodes per checkpoint; x0.98 halves after {log(0.5)/log(0.98):.1f} rounds")
for a, adv, o in ((0.8, 0.5, 1.0), (0.4, -0.5, 0.6)):
    pt = 0.5 * -0.5 + 0.5 * a; tg = a + 0.5; wgt = exp(adv / 0.5); miss = o - tg
    print(f"   weighted flow step, attempt {a:+.1f} (adv {adv:+.1f}), draw -0.5, u 0.5: point {pt:+.2f}, target {tg:.1f}, output {o}, "
          f"miss {miss:+.1f}, squared {miss**2:.2f}, weight {wgt:.4f}, weighted {wgt*miss**2:.4f}, slope {2*wgt*miss:+.3f}")

# ================================================================ U6 Chapter 13 (Pool B)
hr("U6. Chapter 13: Pool B, 'the six demonstrations, scored by a critic'")
print(f"   scores {[float(v) for v in A_B]}; mean {A_B.mean():+.4f}")
for T in (0.5, 1.0, 2.0):
    w = np.exp(A_B / T); sh = w / w.sum()
    print(f"   AWR temperature {T}: sum {w.sum():.4f}; shares " + " ".join(f"{100*v:.2f}%" for v in sh) +
          f"; two not-good {100*sh[:2].sum():.1f}%; right {100*sh[3:].sum():.1f}%")
cut = float(np.percentile(A_B, 30)); tags = A_B > cut
print(f"   30th-percentile cut {cut:+.4f}; tags {['good' if t else 'not good' for t in tags]}")
pgR, pgL = tags[3:].mean(), tags[:3].mean()
print(f"   counting: right {pgR:.4f} x 0.5 = {0.5*pgR:.4f}; left {pgL:.4f} x 0.5 = {0.5*pgL:.4f}; P(right|good) = {pgR/(pgR+pgL):.4f}")
print(f"   median cut {np.percentile(A_B,50):+.4f}; drift +0.3: zero cut tags {[int(v) for v in (A_B+0.3>0)]}, percentile cut {np.percentile(A_B+0.3,30):+.4f}")
G = D[tags]; mg, sg = G.mean(), G.std()
print(f"   one Gaussian on the good four: mean {mg:.4f} sd {sg:.4f} in mug {100*(Phi((0.6-mg)/sg)-Phi((-0.6-mg)/sg)):.1f}%")
for nm, S in (("none", D), ("good", G), ("not good", D[~tags])):
    print(f"   perfect arrow at 0.25, u 0.5 [{nm}]: {arrow(0.25,0.5,S):+.4f}")
for nm, S in (("no tag", D), ("good", G)):
    x = q4(-0.5); line = []
    for k, (u, num, den) in enumerate(((0.0, 1, 4), (0.25, 1, 3), (0.5, 1, 2), (0.75, 1, 1))):
        gs = q4(guess(float(x), u, S)); gap = gs - x; mv = q4(gap * num / den); xn = x + mv
        line.append(f"at {x:+.4f} guess {gs:+.4f} gap {gap:+.4f} move {mv:+.4f} -> {xn:+.4f}"); x = xn
    print(f"   draw -0.5, four steps, {nm} (4 dp, halves up): " + " | ".join(line))
print(f"   draw -0.5, 400 steps: none {run(-0.5,400):+.4f}, good {run(-0.5,400,S=G):+.4f}")
for g in (0, 1, 2, 3, 5, 7):
    e = run(QZ, 400, g=g, S_good=G)
    near = D[np.argmin(np.abs(e[:, None] - D[None, :]), axis=1)]
    print(f"   dial g={g}: counting right {100/(1+3.0**-g):.2f}% | flow right {100*np.mean(e>0):.2f}% | per demo " +
          " ".join(f"{100*np.mean(near==d):.1f}" for d in D) + f" | draw -0.5, four steps -> {run(-0.5,4,g=g,S_good=G):+.4f}")
```

## Appendix B. Its output (`plans/unified_numbers_output.txt`)

```

== U0. Canonical mug (GENTLE.md)
demos [-1.2, -1.0, -0.8, 0.8, 1.0, 1.2]; mean 0.0000; variance 6.16/6 = 1.0267; sd 1.0132
in mug: 2*Phi(0.5922) - 1 = 2*0.7231 - 1 = 0.44625 -> 44.6%; clears 0.5537

== U1. Chapter 8: refinement machine on the straight-line mix (guess, move 1/steps-left of the gap)
draw +0.30, 4 steps: s1: at +0.3000 guess -0.0000 right-share 50.0% -> +0.2250 | s2: at +0.2250 guess +0.1017 right-share 55.0% -> +0.1839 | s3: at +0.1839 guess +0.3441 right-share 67.2% -> +0.2640 | s4: at +0.2640 guess +0.8691 right-share 99.5% -> +0.8691
draw -0.40, 4 steps: s1: at -0.4000 guess -0.0000 right-share 50.0% -> -0.3000 | s2: at -0.3000 guess -0.1353 right-share 43.4% -> -0.2451 | s3: at -0.2451 guess -0.4452 right-share 27.8% -> -0.3451 | s4: at -0.3451 guess -0.8911 right-share 0.1% -> -0.8911
draw +0.30: 10 steps -> +0.8341; exact path (2000 steps) -> +0.8000
in-mug share by number of steps (exact, via the draw threshold):
    2 steps: |draw| < 0.7074 -> 52.07%
    3 steps: |draw| < 0.2403 -> 18.99%
    4 steps: |draw| < 0.0957 -> 7.63%
    5 steps: |draw| < 0.0382 -> 3.04%
   10 steps: |draw| < 0.0005 -> 0.04%
Gaussian score at a = 1.0: log-density -1.419, density 0.242
Gaussian score at a = 0.0: log-density -0.932, density 0.394

== U2. Chapter 9: diffusion (variance-preserving) mix
   heavy : 0.28*1.0 + 0.96*(-0.5) = -0.200
   medium: 0.6*1.0 + 0.8*(-0.5) = +0.200
   light : 0.96*1.0 + 0.28*(-0.5) = +0.820
   training example at medium: noisy 0.2, label -0.5, output -0.3, loss 0.04
   plausibilities at 0.2/medium: 0.5162 0.6065 0.6968 0.9406 0.8825 0.8096 sum 4.4522; guess +0.1849
   pure  : guess always 0.0 -> 100.0% inside the mug
   heavy : share of best guesses inside the mug (exact) 97.2%
   medium: share of best guesses inside the mug (exact) 51.8%
   light : share of best guesses inside the mug (exact) 0.3%
   table at 0.24 (medium): needed draws +1.200 +1.050 +0.900 -0.300 -0.450 -0.600 | plausibilities 0.4868 0.5762 0.6670 0.9560 0.9037 0.8353 | sum 4.4249; right share 0.6090; guess +0.2208
   table at 0.2496 (light): needed draws +5.006 +4.320 +3.634 -1.851 -2.537 -3.223 | plausibilities 0.0000 0.0001 0.0014 0.1802 0.0400 0.0056 | sum 0.2272; right share 0.9936; guess +0.8347
   three-call trace from +0.30 (pure->medium->light->clean): at +0.3000 guess -0.0000 implied noise +0.3000 -> +0.2400 | at +0.2400 guess +0.2208 implied noise +0.1344 -> +0.2496 | at +0.2496 guess +0.8347 implied noise -1.9705 -> +0.8347
      DDPM with fresh draws (-0.5, +0.5) from +0.30: +0.3000 -> -0.4000 -> -0.2214 -> -0.8237
   three-call trace from +0.50 (pure->medium->light->clean): at +0.5000 guess +0.0000 implied noise +0.5000 -> +0.4000 | at +0.4000 guess +0.3581 implied noise +0.2314 -> +0.4086 | at +0.4086 guess +0.8658 implied noise -1.5094 -> +0.8658
      DDPM with fresh draws (-0.5, +0.5) from +0.50: +0.5000 -> -0.4000 -> -0.2214 -> -0.8237
   second start -0.4 -> -0.8529
   three-call trace: starts with |start| < 0.107 still end in the mug
   cosine-100 level 50: alpha-bar 0.4938; signal 0.7027; noise 0.7114
   DDIM  1 steps: in mug 100.00% | start 0.5 -> +0.0003 | start 0.30 -> +0.0002
   DDIM  2 steps: in mug  52.52% | start 0.5 -> +0.4488 | start 0.30 -> +0.2816
   DDIM  3 steps: in mug  22.03% | start 0.5 -> +0.8343 | start 0.30 -> +0.6301
   DDIM  4 steps: in mug  10.78% | start 0.5 -> +0.9350 | start 0.30 -> +0.8630
   DDIM  5 steps: in mug   5.52% | start 0.5 -> +0.9344 | start 0.30 -> +0.8930
   DDIM 10 steps: in mug   0.25% | start 0.5 -> +0.9235 | start 0.30 -> +0.8677
   DDIM 20 steps: in mug   0.00% | start 0.5 -> +0.9266 | start 0.30 -> +0.8347
   the diffusion road of the training pair (draw -0.5, demo +1.0) vs a straight road, by signal share:
      signal share 0.00: diffusion road -0.500 | straight road -0.500
      signal share 0.28: diffusion road -0.200 | straight road -0.080
      signal share 0.60: diffusion road +0.200 | straight road +0.400
      signal share 0.96: diffusion road +0.820 | straight road +0.940
      signal share 1.00: diffusion road +1.000 | straight road +1.000

== U3. Chapter 10: the canonical training line and the six lines through its midpoint
   flow time 0.00: point -0.500
   flow time 0.25: point -0.125
   flow time 0.50: point +0.250
   flow time 0.75: point +0.625
   flow time 1.00: point +1.000
   training step at flow time 0.5: point 0.25, target 1.5, output 1.1 -> loss 0.16, slope -0.80
   six lines through 0.25 at u 0.5: needed draws +1.70 +1.50 +1.30 -0.30 -0.50 -0.70 | plausibilities 0.2357 0.3247 0.4296 0.9560 0.8825 0.7827 | sum 3.6112
   averaged arrow +0.4057; guess +0.4529; right share 0.7259
   exact landings (2000 steps): -1.80->-1.200 -1.20->-1.200 -0.70->-1.000 -0.50->-1.000 -0.25->-0.800 +0.30->+0.800 +0.70->+1.000 +1.20->+1.200 +1.80->+1.200
   sixth boundaries: [-0.9674, -0.4307, 0.0, 0.4307, 0.9674]
   +0.30 step 1: at +0.3000 arrow -0.3000 slope -1.0000 stretch 0.7500
   +0.30 step 2: at +0.2250 arrow -0.1643 slope -0.7343 stretch 0.8164
   +0.30 step 3: at +0.1839 arrow +0.3204 slope +1.4492 stretch 1.3623
   +0.30 step 4: at +0.2640 arrow +2.4203 slope -2.6409 stretch 0.3398
   lands +0.8691; total stretch 0.2834; density 1.3456; log-density +0.2968
   draw -0.5, four steps -> -0.9090; exact -> -1.0000
   straight road vs diffusion road, share of samples ending in the mug (perfect network):
       1 steps: straight 100.00%   diffusion (cosine, DDIM) 100.00%
       2 steps: straight  52.07%   diffusion (cosine, DDIM)  52.52%
       3 steps: straight  18.99%   diffusion (cosine, DDIM)  22.03%
       4 steps: straight   7.63%   diffusion (cosine, DDIM)  10.78%
       5 steps: straight   3.04%   diffusion (cosine, DDIM)   5.52%
      10 steps: straight   0.04%   diffusion (cosine, DDIM)   0.25%

== U3b. The log-probability bill (one LeHome chunk), with SB3's default 10 epochs
   360 numbers x 10 steps = 3,600 backward passes per log-probability
   PPO: once when collected + once per epoch = 11 per chunk per update -> 39,600 passes; a Gaussian: 11 formula evaluations
   sampling one chunk: 10 network calls

== U3c. Weighted regression preview (10.6): critic scores of the six demos, temperature 1 (LeHome's)
   weights 0.41 0.82 1.11 1.82 6.05 1.35 sum 11.55; shares 3.5% 7.1% 9.6% 15.8% 52.4% 11.7% ; right 79.8%
   weighted flow right share (exact) 79.8%
   draw -0.50: unweighted -> -1.000; weighted -> +0.800
   draw +0.30: unweighted -> +0.800; weighted -> +1.000

== U4. Chapter 11: words pick the mode; pi0.5 loss and heads on the canonical line
   +0.30, ten steps, no instruction: first arrow -0.30; lands +0.8341; exact +0.8000
   +0.30, ten steps, 'left': first arrow -1.30; lands -0.9468; exact -1.0000
   ten steps, no instruction (exact): left 49.98%  in mug 0.04%  right 49.98%
   ten steps, 'left': every draw lands left of the mug: max landing -0.800
   perfect arrows at point 0.25, u 0.5: none +0.4057; 'right' +1.4736
   L_flow (Section 10.2's line, 'go around the right of the mug') = 0.16; L_text = -ln 0.6 = 0.511
   L_post = 0.511 + 10 x 0.16 = 2.111; actions' share 75.8% (without the 10: 0.671, 23.9%)
   success head guess 0.5 (Pool A: 3 of 6 attempts clear); targets: clears 1 - 0.5 = +0.5, hits 0 - 0.5 = -0.5
   BCE(clear) = -ln 0.5 = 0.693; chunk head says 0.2 for -1.0 -> MSE (0.2 - 0.5)^2 = 0.09
   without detach: slope wrt success guess 2(0.2 - 1 + 0.5) = -0.60; loss zero at guess 0.8
   with detach: slope wrt chunk output 2(0.2 - 0.5) = -0.60
   heads loss: 0.16 + 0.05 x 0.693 + 0.1 x 0.09 = 0.160 + 0.035 + 0.009 = 0.204; actions 78.6%
   all weights 1: 0.16 + 0.693 + 0.09 = 0.943; actions 17.0%

== U5. Chapter 12: Pool A, 'six attempts on the arm' (success = clears the band, |a| >= 0.6)
   attempts [-1.0, -0.5, 0.2, 0.4, 0.8, 1.0]; rewards [1, 0, 0, 0, 1, 1]; usual outcome 0.5; advantages [0.5, -0.5, -0.5, -0.5, 0.5, 0.5]
   temperature inf: weights succ 1.0000 fail 1.0000; share each succ 16.67% each fail 16.67%; successes 50.0%
   temperature 2: weights succ 1.2840 fail 0.7788; share each succ 20.75% each fail 12.58%; successes 62.2%
   temperature 1: weights succ 1.6487 fail 0.6065; share each succ 24.37% each fail 8.96%; successes 73.1%
   temperature 0.5: weights succ 2.7183 fail 0.3679; share each succ 29.36% each fail 3.97%; successes 88.1%
   temperature 0.25: weights succ 7.3891 fail 0.1353; share each succ 32.73% each fail 0.60%; successes 98.2%
   temperature 0.5: sum 9.2585; 1,000 draws -> 294 per success, 40 per failure; loudness ratio 7.389
   PPO on a = +0.8 (advantage +0.5), sd 1.0132: heights 0.2883 0.3304 0.3642; ratios 1.146 1.263
   scores: step 1 min(0.573, 0.573); step 2 min(0.632, 0.600)
   ratio reaches 1.2 at mean 0.2846; log-heights -1.2438 -1.1074 diff 0.1364
   log wobble +-0.7 -> ratio 0.497 to 2.014; span / window = 3.8x
   LeHome sampler cap e^4 = 54.60; 40 min / 30 s = 80 episodes per checkpoint; x0.98 halves after 34.3 rounds
   weighted flow step, attempt +0.8 (adv +0.5), draw -0.5, u 0.5: point +0.15, target 1.3, output 1.0, miss -0.3, squared 0.09, weight 2.7183, weighted 0.2446, slope -1.631
   weighted flow step, attempt +0.4 (adv -0.5), draw -0.5, u 0.5: point -0.05, target 0.9, output 0.6, miss -0.3, squared 0.09, weight 0.3679, weighted 0.0331, slope -0.221

== U6. Chapter 13: Pool B, 'the six demonstrations, scored by a critic'
   scores [-0.9, -0.2, 0.1, 0.6, 1.8, 0.3]; mean +0.2833
   AWR temperature 0.5: sum 43.7975; shares 0.38% 1.53% 2.79% 7.58% 83.56% 4.16%; two not-good 1.9%; right 95.3%
   AWR temperature 1.0: sum 11.5521; shares 3.52% 7.09% 9.57% 15.77% 52.37% 11.68%; two not-good 10.6%; right 79.8%
   AWR temperature 2.0: sum 7.5650; shares 8.43% 11.96% 13.90% 17.84% 32.51% 15.36%; two not-good 20.4%; right 65.7%
   30th-percentile cut -0.0500; tags ['not good', 'not good', 'good', 'good', 'good', 'good']
   counting: right 1.0000 x 0.5 = 0.5000; left 0.3333 x 0.5 = 0.1667; P(right|good) = 0.7500
   median cut +0.2000; drift +0.3: zero cut tags [0, 1, 1, 1, 1, 1], percentile cut +0.2500
   one Gaussian on the good four: mean 0.5500 sd 0.7921 in mug 45.2%
   perfect arrow at 0.25, u 0.5 [none]: +0.4057
   perfect arrow at 0.25, u 0.5 [good]: +0.9704
   perfect arrow at 0.25, u 0.5 [not good]: -2.6683
   draw -0.5, four steps, no tag (4 dp, halves up): at -0.5000 guess -0.0000 gap +0.5000 move +0.1250 -> -0.3750 | at -0.3750 guess -0.1686 gap +0.2064 move +0.0688 -> -0.3062 | at -0.3062 guess -0.5363 gap -0.2301 move -0.1151 -> -0.4213 | at -0.4213 guess -0.9090 gap -0.4877 move -0.4877 -> -0.9090
   draw -0.5, four steps, good (4 dp, halves up): at -0.5000 guess +0.5500 gap +1.0500 move +0.2625 -> -0.2375 | at -0.2375 guess +0.4711 gap +0.7086 move +0.2362 -> -0.0013 | at -0.0013 guess +0.4660 gap +0.4673 move +0.2337 -> +0.2324 | at +0.2324 guess +0.8583 gap +0.6259 move +0.6259 -> +0.8583
   draw -0.5, 400 steps: none -1.0000, good +0.8000
   dial g=0: counting right 50.00% | flow right 50.00% | per demo 16.6 16.7 16.7 16.7 16.7 16.6 | draw -0.5, four steps -> -0.9090
   dial g=1: counting right 75.00% | flow right 75.05% | per demo 0.0 0.0 24.9 25.1 25.1 24.9 | draw -0.5, four steps -> +0.8583
   dial g=2: counting right 90.00% | flow right 92.42% | per demo 0.0 0.0 7.6 23.3 33.2 35.9 | draw -0.5, four steps -> +0.9716
   dial g=3: counting right 96.43% | flow right 98.42% | per demo 0.0 0.0 1.6 12.7 36.4 49.4 | draw -0.5, four steps -> +1.0276
   dial g=5: counting right 99.59% | flow right 99.98% | per demo 0.0 0.0 0.0 0.9 21.1 78.1 | draw -0.5, four steps -> +1.0878
   dial g=7: counting right 99.95% | flow right 100.00% | per demo 0.0 0.0 0.0 0.0 4.3 95.7 | draw -0.5, four steps -> +1.1284
```
