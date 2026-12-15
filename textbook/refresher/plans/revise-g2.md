# Revision g2: Cards 4 and 5 (r04, r05), after the cold-reader and technical reviews

The checker reports "(no violations)" on both cards: r04 has 1,529 words and 12 inline TeX, r05 has 1,554 words and 19 inline TeX. Every box is under its cap.
Rendered page counts: r04 5 and r05 5 (both were 4), on ports 9546 and 9547. I looked at every page at 70 dpi and at each figure at 150 dpi.

Figures were regenerated from the scripts and spliced in:
- `plans/figs/fig04_1.py`
- `plans/figs/fig_diagrams_r04_r05.py` (`4` or `5`)
- `plans/figs/fig05_2.py`, which now takes `2` or `3` and prints one figure each.

## Major findings

| finding | what I did |
|---|---|
| r04 thread sentence was weak, with no PG step and no contrast (cold) | Split into two paragraphs, as suggested. The second reads: PG pushed a3 in proportion to its +2 (Card 2), and PPO stopped at 0.40, a ratio of 1.2 (Card 3). "AWR does not nudge. It writes down the target, 84.4% on a3 at β = 1, and regresses the network onto it." I used "does not nudge" instead of "takes no small steps". |
| r04 never said "AWR tilts the data's policy" (Card 6 relies on it), and π_β was unused (cold + tech) | The idea paragraph now says that AWR tilts the data's own policy π_β: each action's logged share times its weight, rescaled to sum to 1. With 100 logs each, the tilt is just the weights rescaled. The takeaway now begins "AWR tilts the data's policy…". |
| r04 "Plain AWR never asks a critic anything" contradicts Â = G − V (cold) | Now reads "…never asks a critic about an action it did not log: its V only scores states in the data." |
| r04 Fig 4.2 columns misaligned (cold) | In the AWAC row, column 2 now holds the judge: "Â = Q(s,a) − avg Q", "Q critic, Bellman targets", "avg over a′ drawn from π". Column 3 is "w = exp(Â / β)", "the same, capped at 20"; Lab 3 caps at 20 (lab3_awac.py:13, F§6.2 item 2b). "only the judge changes" is centred on column 2, with a dashed guide. The suggested title "Â = Q(s, a) − avg Q(s, a′)" was too wide for the 136-px box, so I shortened it. I dropped "two critics (Card 5)" from the box. |
| r04 dead-data pitfall ignored the capped-β result (cold + tech; FACTS MUST-NOT) | Rewritten. Without a cap, β = 0.03 fell to 3.7% success. With the cap at 20, a tiny β becomes filtered BC ("your Lab 2 saw the ESS rise again"): good frames all at the cap, the rest near 0. Then the ESS advice. |
| r04 rover box: "actor held fixed", the hard-to-parse 69% sentence, and a crash rate in the interval column (cold + tech) | Calc row now reads `3.7 %  [2, 6]  11 / 0 / 0`; [2, 6] comes from FACTS.md's F§5.6 table. The crash rate moved to the prose: "collapsed into crashes (78 %)". The ablation now reads "Given AWAC's exact actor update but the Monte Carlo advantage…", and its row label is "AWAC actor update, Monte Carlo Â". For 69% I used "The reason the data supports:" instead of the cold reader's "Why:", because F§6.2 item 3 says to present it as an explanation, not a proven cause. Added "in total steps" (F§6.2 item 6). |
| r04 AWAC "same state" was given as the reason for "better action", stated too strongly (tech) | Replaced with the tech wording: TD from every transition, so Q averages over what usually follows, and Â *leans toward* "better action". |
| r05 never said how it differs from AWAC; "Card 4's three grasps"; "kept 84.4%" (cold) | Applied as given: AWAC used the critic only to re-weight logged actions, while this actor goes wherever the critic points. The comparison now reads "where AWR at β = 1 put 84.4%". |
| r05 "score function" and "22 times fewer samples" were compressed (cold) | Applied, and the paragraph now says the Gaussian actor is "where both estimates exist". It also writes the pathwise sample as a_θ(s, z); see the alignment note below. |
| r05 Fig 5.2 labels overlapped, "4" was used twice, and the panel sat in the wrong section (cold + tech) | Took the optional split. **Figure 5.2** is now full-width horizontal bars (87 / 42 / 4) and sits in the actor section, after the paragraph that cites it. Its labels are "Card 2's push: needs log π", "needs log π" and "needs Q's slope". The footer reads "All three average to the same true gradient; the score function needs ≈ 22× the samples of pathwise for the same noise." **Figure 5.3** is the coin flip, full width, in the overestimation section. Its row labels sit left of x = 240 and the values sit beside the dots, so nothing crosses the true-value line. |
| r05 rover prose named the min as the cause and said "every check" too broadly (tech) | Applied the tech wording: "from 40k on…; consistent with the minimum's undershoot on the coin flip, though the lab did not isolate the cause" (F§8.12 item 6). |

## Minor findings (all applied unless noted)

- r05 LeHome/DPG: now "a 12-joint, two-arm robot with only 3 values per joint". The book's 531,441 is LeHome's bimanual action, so "a 12-joint arm" would be wrong. DPG and DDPG are expanded.
- r05 thread 4: the takeaway gains "no log π needed". After Figure 5.2 I added: "What TD3 needs from the policy: a deterministic, differentiable action, so the critic's slope can flow back into the actor, and no log π anywhere."
- r05 rover calc: the header is now "one critic (to 100k) / two critics (to 300k)", and the last row shows "not run" for one critic. The lead-in now says "soft (entropy-included) discounted return" (F§8.1, G_soft).
- r05 knobs:
  - The column is now "what it trades", with a trade in every cell.
  - `learning_starts` is "random-action warm-up…" at "1,000 (10,000 on HalfCheetah, Ant)", from FG §5.7.3.
  - The train box now says "like the authors' current code (the paper used 1,000)", which reconciles it with the 25,000 warm-up.
- r05 ratio toy: now points to Card 3's rover toy and says "ten updates" (FG §5.1.3).
- r05 "underestimate is avoided": reworded in the prose and in recall item 2.
- r05 symbols: "d = 1 … (never for a time limit)". Added μ_θ̄, z, a_θ(s, z), σ_sm and κ.
- r05 Fig 5.1: the Q labels are now blue (#4878a8) and two-line, e.g. "Q(A, advance) / = 0.878". The back-off label moved above the curve to avoid it. The caption says "(blue)" and "each value belongs to one (state, action) pair".
- r05 spike: now "diluted rather than copied whole into the target" (FG §5.6.7).
- r05 action-box clip: took the cheaper option. After the equation it now reads "the result is then clipped to the action box", and the equation itself is unchanged.
- r05 code: `-Q(s, actor(s)).mean()` used to break after the hyphen. A word joiner (U+2060) after "-" now prevents that.
- r04 symbols: applied the cold list, which includes the β-name-tag warning and Q (Card 1).
- r04 property paragraph: "Its log π is only BC's term, so it can be swapped… (for flow matching, a well-tested heuristic rather than a theorem)". That last phrase is the book's §4.6 wording. Added "PPO's ratio and SAC's log π at its own samples allow no such swap." I did not use the cold wording "never needs log π at an action the policy picked itself, and never a ratio, which PPO and SAC both need", because it reads as if SAC needs a ratio.
- r04 Fig 4.1: the a4 slot is now a 3-px dashed rect at y 165, with its "0" at y 160. The caption says "flat dashed slot".
- r04 phrases: "exp of its advantage divided by β", "Both the critic and the actor learn off-policy", "48.6 hours of arm time".
- r04 recall item 1: replaced with the β-direction question.
- r04 ±10° / 9%: now "Log the leader arm's joint commands and every wrist delta…" (FG §4.2.2 is a hypothetical log) and "about 9% of the time near the grasp" (FG §4.3.2).
- r04 handoff: "built to avoid the usual crash at the handoff".
- r04 Field Guide line: "§4.1–§4.2 offline data · §4.3 BC · …", checked against the ch04 headings.
- r04 train box: now reads "10 random-action Pendulum episodes (arrays O, A, R, T, TO), so it proves the call path, nothing more".
- **Declined:** the cold fix "actor loss neared 4 × 10^4: the raw-advantages pitfall above, live". libraries.md's 2026-12-15 correction says the size comes from d3rlpy summing over the batch, with softmax weights, and does not depend on `lam`. It is not a raw-advantage effect, and the old sentence implied the same wrong cause. It now reads "The logged actor loss is a sum over the batch (about 4 × 10^4 here): read its trend, not its size", which matches Card 9.

## Notes source change

- `notes/rover-facts.md`: β = 0.03 uncapped now carries its interval, "3.7 % [2, 6]" (FACTS.md F§5.6 table, line 474), so the card's number has a source in the notes.

## Layout

- r04 went to 5 pages because of the added text (+250 words). Figure 4.1 now sits after the phantom-a4 paragraph, which also suits the content: the figure shows a4 right after the text introduces it. In the first try, a figure placed right after P2 left a third of page 1 blank. Placing it at the end of the section split AWAC's colon intro from its key equation. In this placement the AWAC section starts at the top of page 3. Page 1 ends with about 5 blank lines, because the figure cannot split. Page 5 holds the train and recall boxes.
- r05 went to 5 pages: the split figure adds about 12 lines, and its page breaks fall at h2s. I saw no collisions at 150 dpi in Figures 4.1, 4.2, 5.1, 5.2 or 5.3.

## For the other cards (map, side by side, cheat sheet)

- Card 5 now has **three** figures. The coin flip is **Figure 5.3**, not "Figure 5.2, right". No other card cited either one.
- Card 5 now defines **a_θ(s, z)** (a Gaussian actor's sample: mean plus spread times z) and z, which backs Card 6's "Reused (Card 5): … the sample a_θ(s, z)".
- Card 4 now says **"AWR tilts the data's own policy π_β"** in so many words, so Card 6 line 130 has its anchor.
- Wording to reuse:
  - AWAC: "on this dataset, the judge made the difference"; "built to avoid the usual crash at the handoff"; "going online neither crashed nor measurably improved it".
  - PPO: "the better deal in total steps".
  - Two critics: "leaned the other way, consistent with … though the lab did not isolate the cause".
  - Probe: Q minus the *soft* discounted return.
  - TD3 needs "a deterministic, differentiable action, and no log π".
  - TD3 warm-up: paper 1,000 (10,000 HalfCheetah/Ant), SB3 100, authors' current code and CleanRL 25,000.
