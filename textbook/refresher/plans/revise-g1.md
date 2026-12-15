# Revision g1: Cards 1–3 (r01, r02, r03), after the cold-reader and technical reviews

The checker reports "(no violations)" on all three cards. Rendered page counts: r01 4, r02 4, r03 5 (ports 9517/9518).
Figures were regenerated from `plans/figs/r0{1,2,3}_figs.py` and pasted in with `inject.py`.

## Major findings

| finding | what I did |
|---|---|
| r03 rover box: the mean-action vs sampled-action finding was credited to the 5M run (both reviewers) | Split into two paragraphs. Lab 1's 1M runs get the plateau, the crash rate and the mean-vs-sampled finding. The 5M run (PPO_9) gets only the value-loss rise, 100 → 500. I left out the tech fix's "55–60 % by 100k–150k" to keep each sentence to 3 numbers or fewer. |
| r03 ratio toy: 0.162 was never interpreted, and the Gaussian exponent was hidden (cold) | Calc line is now `e^(−2²/2) ÷ e^(−0.6²/2) = … = 0.162`, plus a line "bell-curve heights at 2 and at 0.6 spreads (same spread)". Added a sentence after the block: "rarely picks… full weight, as if the ratio were 1 instead of 0.162". Removed "at full weight" from the sentence before, so it isn't said twice. |
| r01 table: "on your bench" put LeHome on his bench, and LeHome was never glossed (cold) | Header is now "on a real robot". The intro gains a gloss: LeHome is the book's running case, the two-arm garment-folding solution that won the challenge's online round. No author name (rule 8). Row 3 is now "600 steps × 12 numbers = 7,200 choices, 1 bit back". |
| r02 plain box: the "≈" sentence needed decoding (cold) | Now names the γ<sup>t</sup> factor and why code drops it, matching ch02:234. |
| r02 claimed later cards never differentiate log π; that is false for PPO, AWAC and SAC (tech) | Narrowed the claim to Part III: it weights data by the advantage (Card 4's idea, with the policy's own loss in place of log π), conditions on it, or ranks chunks by it. Also used the cold reader's "What survives is the advantage itself." |
| r01 train box: "every library here uses Gymnasium" is unsupported (tech) | Now reads "SB3 talks to the world through the Gymnasium interface." |
| r01 Fig 1.1: the label said all 15 numbers come from one swept beam (tech) | Label is now "15 numbers (swept sonar, dead-reckoned goal, last action), plus a shaped reward". Changed in r01_figs.py and re-injected. |

## Minor findings (all applied unless noted)

- r03 §3.6 pointer (tech): the prose now reads "§3.6.1 starts from 4 epochs, and its §3.4.5 code uses minibatch 512 and entropy 0.01". The table column is renamed "Field Guide §3.4.5 / §3.6.1". I checked this against ch03:195, 203 and 374. **REFRESHER.md §6 is fixed the same way.**
- r03 table header: now "your runs (SB3 defaults, 8 envs)".
- r03 1M-scope plateau sentence: merged into the Lab 1 paragraph above.
- r03 pitfall: "clips nothing" is now "almost never binds (only ratios above 11 count)".
- r03 Fig 3.2 caption: "almost all" is now "about three quarters". **Declined** the "(0.219)": it is not in toy_numbers_output.txt (rule 5), and the stacked bar already shows it.
- r03 KL bands: added that sitting below the bands is not a fault. Your SB3-default baselines ran at a median approx KL of about 0.006 (libraries.md SB3 card), and the reward curve tells timid from converged (ch03:382). **Declined** the "clip fraction about 0.06": it appears in no source note.
- r03 breath: both reviewers flagged it. Now: "20 % more likely (if it was good) or 20 % less likely (if it was bad)".
- r03 train box, rsl_rl: merged both fixes. Isaac Lab's docs only say to start there; "24–32 steps per env, 5 epochs, KL-adaptive lr" are attributed to its task configs.
- r03 train box, n_steps: the intro now says the run only checks the call path. The PPO line carries "# 1024, not 2048: 2 updates in 2k steps", so the code is 8 lines.
- r03 Fig 3.1 caption: explains that dots are labelled with probability (÷ the old 1/3) and that the slope inside the window is Card 2's push.
- r03 Fig 3.2 labels: "0.31 Monte Carlo" now sits right of its dot, start-anchored at x 325, y 53. "0.285" moved to y 58.2, left of its dot. Checked at 150 dpi.
- r03 KL gloss "(how differently the new policy acts from the old one)": matches ch03:96, "KL measures behavior".
- r03 small wording fixes:
  - "why pay for large steps" → "rather than forbid big moves, why not stop rewarding them?"
  - "no ceiling" → "no floor".
  - Recall item 2 now says the bad action gets no gradient.
  - "The two Greek letters do different jobs."
  - Threads paragraph gains "; from Card 4 on, the data is kept".
- r02 thread toy: the prose now gives Â = −1/0/+2 and says the current policy picks each grasp a third of the time. Fig 2.2's title says "sampled", not "logged".
- r02 recall item 2 now tests a2's dip (the tug of war).
- r02 symbols: added J(θ) and τ.
- r02 calc lines: "shared push / signal (the 101 beat the 100) / size".
- r02 rover box: GAE already subtracts V. SB3 normalizes per minibatch of 64 (checked in the rover venv, ppo.py:216-219). The knobs-table cell now says "(SB3: per minibatch)".
- r02 "exact" is now "loses nothing on average and removes their noise".
- r02 "every later card builds on" is now "PPO (Card 3) builds on".
- r02 "Nobody trains plain REINFORCE" is now "You will rarely train…".
- r01: added the baseline sentence under the "…a baseline" heading. Rewrote the Fig 1.2 caption to tie V to G₀/G₂. Changed the effective-horizon wording to "two thirds of the discount's total weight". The random policy now shows "0 % [0 %, 4 %]". The anchors now read "with its mean action… 76 %". The h2 is now "The two definitions" (the id is still r01-equation).

## Layout

- r03 page 3 ends early: the knobs table doesn't fit, and moved whole to page 4. By my estimate even a compact table would not fit the gap (about 120 px free at 70 dpi against about 165 px), so I accepted it rather than cut content.
- In the first render, the r03 ratio-calc line wrapped; I shortened it.
- No other layout problems on any page.
