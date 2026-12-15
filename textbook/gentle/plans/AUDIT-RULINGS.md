# Editor's rulings on the whole-edition audit (binding)

The full text of each finding is in `AUDIT.md`. Ids look like `[coh0]` (coherence reader), `[ref0]`
(cross-reference and number auditor) and `[cov0]` (coverage auditor).

- Unless a ruling below says otherwise, apply the finding's FIX as written.
- These rulings rank above EDITOR.md and UNIFIED.md where they conflict.
- Every number you add or change must be recomputed in Python. You may import
  `plans/unified_numbers.py`.
- Budgets still hold (`check_gentle.py` must stay clean). Pay for additions by cutting side remarks,
  never core-intuition teaching.

## Edition-wide rulings

- **R1, the word "score" (coh2).** "Score" now means only a critic's number about an action or
  episode (Section 10.6, Chapter 13). Replacements elsewhere:
  - a log-probability is "how likely";
  - PPO's clipped quantity is "PPO's objective";
  - a loss value is "loss";
  - the diffusion score function is defined once, in Chapter 9's words box (cov2), as "the score
    function, a different use of the word".
- **R2, temperatures (coh3).** There are three different temperatures; name which one at each
  first collision:
  - the sampling-noise temperature (LeHome, 0.7–0.9);
  - SAC's entropy temperature (Chapter 6);
  - AWR's temperature (the weight's sharpness).
- **R3, the scene (coh1).** In Chapter 8 the robot swings around the mug's body to grasp it. The
  handle is not mentioned. Chapter 13 adds the handle pointing right as a new detail. Chapter 12
  says "grasped the mug".
- **R4, Pool A (coh0, critical).** The six attempts on the arm come from a real, half-trained
  network early in fine-tuning, together with the real arm's imprecision. They do not come from the
  perfect network of Chapters 8–10, which almost never hits the mug. Closing that gap is RL's job.
  - Say this where Pool A first appears (§11.5) and again in §12.3.
  - §12.2: "It can represent both swings, so once well trained its samples go around the mug…".
  - §12.1: add the parenthetical that the Gaussian itself would clear about 55% (Section 8.2), and
    that both worlds get the critic's 0.5 so that only the update rule differs.
- **R5, format (coh21).**
  - The symbols line is `Symbols in this chapter. New: … Reused: …`, not bold.
  - Checkpoint bullets end with "(Section N.x)".
  - Chapters 8–12 end with a short `<p><strong>Next.</strong> …</p>` after Go deeper. Chapter 13
    instead ends by pointing to Field Guide Part IV (Chapter 14) and to the bridge appendix.
  - Quote style is normalized by the editor afterwards. Do not spend effort on it.
- **R6, analogies (coh11, coh12).** Each analogy lives in one chapter; later chapters recall it in a
  clause. Each repeated fact is stated once, with pointers elsewhere:
  - SAC's three uses of the log-probability are stated in §8.1;
  - the opener "strange for about ten minutes…" stays in Chapter 8 only.

## Per chapter

### Chapter 8 (`ch08-why-gaussian-fails.html`)
- coh1, the scene (R3).
- coh2:
  - §8.6 title: "The price: no cheap probability";
  - "Scoring an action" becomes "Checking how likely an action is";
  - adjust the takeaways to match.
- coh3: "SAC's entropy temperature" in the §8.1 reminder.
- coh15: rewrite §8.3's latency as the finding says. The 100 ms is labelled illustrative.
- coh16: in §8.4, do not quote a ten-step landing for the draw −0.5 that a reader could set against
  Chapter 10's four-step −0.91. Write "becomes a left swing".
- ref0:
  - KE2 is written in words, as `\underbrace{\mu}_{\text{best guess}} = \frac{\text{sum of the six
    demos}}{6}`;
  - no `a_1 … a_6`;
  - μ stays in the symbols line.
- ref1: KE3 and its reading use "point", for example `\text{next point} = \text{point} +
  \frac{1}{\text{steps left}}(\hat a - \text{point})`. The letter a keeps one meaning, the action.
- ref4: "(Chapters 5–6)", phrased as the finding suggests.
- R5 format.

### Chapter 9 (`ch09-diffusion.html`)
- coh11:
  - remove the "strange for about ten minutes" opener and start from the next paragraph;
  - compress §9.1's "random input gives the average" obvious try to one or two sentences ending
    "(Section 8.4)".
- coh14:
  - §9.1: add the clause that Chapter 8's noise level was a share, while here a level is a numbered
    notch;
  - "noisy action" replaces "sample" in the §9.3 table and in Figure 9.4;
  - the KE3 label is "the guess".
- coh16: the §9.2 sentence about the straight-line shares, pointing to Section 10.3.
- coh2 / cov2:
  - Go deeper: no bare "(the score)";
  - the words box gains a "Score function" entry, about 30 words. It is a different use of the word
    from a critic's score: the direction in which noisy actions get denser. The noise guess is it
    turned around and scaled, so noise model, score model and denoiser name one network.
- cov9: the EMA sentence goes in §9.5, in the pitfalls or the main line.
- ref10: the bar label reads "0.00%".
- R5 format, plus a "Next." line: Chapter 10 straightens the road.

### Chapter 10 (`ch10-flow-matching.html`)
- coh5: §10.1 says plainly that the failing step is a plain step holding its direction (Section
  8.5's kind), not Chapter 9's re-mix, which stays on the bent road by bookkeeping.
  - Relabel Figure 10.1, box 1.
  - Split the calc into two short blocks and drop the "tinier nudge" four-decimal values.
- coh7: §10.5 owns the bill (3,600 / 39,600, Figure 10.6, the 10-epoch note). Shorten §10.5's "the
  per-step ratio is undefined" argument to one sentence ending "(Section 12.2)".
- coh3:
  - §10.4 LeHome box: "a noise temperature (how wide the draw is; unrelated to AWR's temperature in
    Section 10.6)";
  - §10.6: "temperature 1, LeHome's setting for this weight";
  - §10.5 rig box: "SAC's entropy temperature".
- coh11: compress §10.2's obvious try to one or two sentences plus "(Section 8.4)". The §10.5 rig
  box points to Section 8.1 for SAC's three uses instead of restating them.
- coh13: the comparison table and the determinism paragraph credit DDIM (Section 9.4) as the
  finding says.
- coh14: the code loop uses `i`, not `k`.
- coh2: the §10.3 calc's "score" becomes "loss".
- coh19: at §10.6's first mention, π*0.6 is "Physical Intelligence's newest model in the π family,
  met properly in Section 11.5".
- ref6: "(Chapter 1; Chapter 3 estimates it with GAE)".
- ref7: write the loss with `( … )^2` as Chapters 12–13 do, and add one sentence: for a whole
  chunk, square each of the 360 differences and add them up.
- cov6: in the words box, "Interpolant" replaces "Rectified flow".
- R5 format, plus a "Next." line.

### Chapter 11 (`ch11-vla.html`)
- coh0 / R4: the half-trained-network sentence goes where Pool A first appears in §11.5.
- coh14: drop "a step count" from the K warning.
- coh15: §11.6, "the first 5 of 30 (LeHome tunes 3 to 5 per garment; we use 5)".
- coh17: delete the Field Guide §11.7 rounding parenthesis.
- coh18: the next-word loss explanation moves into §11.1's main line, at its first use. The quick
  reminder keeps only the link to PPO's log-probability (a Chapters 1–7 idea).
- ref2: the rig box's n_action_steps wording, as the finding says.
- ref5: "(Chapter 1; used in Chapters 3–6)".
- ref8: rewrite L454's inline symbols in words, or fix the symbols-line claim.
- ref9: add "here the k stands for key, not Chapter 9's noise level" to the symbols line.
- cov1: the about-40-word sentence on the checkpoint probe, the TTC probe and the training-only FAST
  query, in the §11.5 main text. Cut the papers box's "Embodiment" line to pay for it.
- cov8: the sentence marking which of the 783 prefix tokens are LeHome additions.
- R5 format, plus a "Next." line.

### Chapter 12 (`ch12-ppo-vs-vla.html`)
- coh0 / R4: the §12.1 parenthetical, the §12.2 wording, and the §12.3 half-trained sentence.
- coh1: "grasped the mug".
- coh2:
  - the KE1 label is "PPO's objective";
  - §12.3: "PPO's objective is built out of the probability itself";
  - §12.2 takeaway: "cannot say cheaply or steadily how likely its actions were".
- coh4: the two forward sentences change as the finding says (Chapter 13 uses six demonstrations
  scored by a critic; "keeps every recorded action at full weight").
- coh6: before KE2 and KE3, add the back-references to Section 10.6. Trim the AWR reminder to its
  sharpness point.
- coh7: §12.2 Failure 1 becomes a recap of at most 150 words that points to Section 10.5 and
  Figure 10.6.
  - Delete Figure 12.3 and its calc block. Renumber the later figures and every "Figure 12.x"
    reference inside Chapter 12.
  - grep the other gentle chapters for "Figure 12." and report any hits; do not edit them.
  - §12.2 keeps, and owns, the "no per-step ratio inside a chunk" argument and the push-away
    argument.
- coh9: redraw the two-step chunk plane with Figure 8.5's shaded cross (both bands), and say so.
- coh11 / coh12:
  - the rig box drops SAC's three uses and points to Section 8.1;
  - replace the bakery and lookup-table analogies with clause-recalls of Section 8.4's stamping
    machine and Section 10.5's dough.
- cov4: the damped-baseline gloss goes in the papers box.
- cov5: the "importance ratio" wording goes in the papers box.
- Pay for both papers-box additions by dropping its RECAP-expansion sentence.
- cov10: one checkpoint bullet, or one takeaway line, on each family's characteristic failure on a
  towel fold.
- R5 format, plus a "Next." line.

### Chapter 13 (`ch13-recap.html`)
- coh4: open with the hand-off from Chapter 12, as the finding says.
- coh1: "Now add a detail Chapter 8 left out: the handle points to the right."
- coh6: the §13.1 AWR reminder is trimmed to the pointer plus 88.1% / 4.0%.
- coh8: rewrite "Section 10.4's shortcut" as the finding says.
- coh17:
  - the hand runs use 3 decimals throughout, recomputed so that every line checks by hand at 3
    decimals;
  - drop the "rounds to" lines and the rounding sentence;
  - §13.1's calc shrinks to the totals and the two shares.
  - Endpoint numbers that appear elsewhere in the book (−0.909, +0.858) must still agree.
- coh19: "π*0.6, which you met in Sections 10.6 and 11.5".
- coh20: the §13.5 "this 'away' is not Section 12.2's" sentence.
- cov2: the deeper-box sentence on scores.
- cov7: the adaRMS clause in §13.6.
- R5: end by pointing to Field Guide Part IV (Chapter 14) and to the bridge appendix ("Appendix:
  bridge back to the full edition").

### Frontmatter and the bridge appendix: the editor and the appendix agent
- coh18 and ref3 (the frontmatter wording) and cov0 (the section map): handled by the editor and
  the appendix agent.
- The appendix also carries cov3's two-line CFG reconciliation.
