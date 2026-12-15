# Fix F3: r06-sac.html, r07-rlpd.html (2026-12-15)

Rulings followed: AUDIT-RULINGS.md G1–G9. Checker: both cards report no violations. Standalone renders, which match the book layout because only the chapter page break is dropped: Card 6 is 4 pages, Card 7 is 4 pages (G3 target ≤ 4). Every figure is whole, no heading is stranded, and each last page is about 85 % full.

| finding | outcome |
|---|---|
| coherence3 | **applied.** r07 bill: "UTD 20 × 10 critics = 200 single-critic gradient steps per robot step." |
| coherence4 (Card 7 part) | **adapted.** Same qualifier, split into two sentences to keep ≤ 3 numbers per sentence (contract rule 9): "Your rig’s actor runs at 10 Hz, but resets and your pauses bring a session’s average down to 5–7 steps per second. At that rate, 160k steps is 6.3–8.9 hours of the arm moving." Checked against FG §6.7.6, §7.4.2 and the Ch 7 rig table (actor on the arm at 10 Hz). Satisfies G6. |
| coherence13 | **adapted.** r06 symbols line: added "\(\mathcal{D}\) the replay buffer · \(J_\pi\) the actor’s loss". Moved the noise to Reused (Card 5) as "\(z \sim \mathcal{N}(0, I)\)", which also covers the \(\mathcal{N}(0, I)\) the finding flagged. \(a_\theta(s,z)\) stays under New because F2’s cold12 removes it from Card 5’s symbols line. It now reads "Card 5’s sample, now squashed by tanh", with the mean \(\mu_\theta\) (TD3’s actor, now a centre) plus the spread \(\sigma_\theta\) times the noise. |
| coherence16 | **applied.** r06 knob renamed "critic updates per env step (UTD)". |
| coherence35 | **applied.** Deleted "Half of every batch is prior data, and the target trusts the lower of two random critics." The paragraph now starts "The actor’s loss is Card 6’s…". |
- cold0: still split in the full build (standalone --only renders do not show it). The verifier fixed it by making the right panel's rotated y-axis label horizontal (r07 and plans/figs/fig07_svg.py). Check figures in a full build, not --only.
| cold6 (r06 part) | **adapted.** Deleted the rover calc rows "SAC vs PPO at 50k" (both lines) and "later". The paragraph now says "SAC against PPO at matched steps: Card 8." The sentence went into the paragraph, not the calc block. Dropped "Three seeds cannot pin down the 50k gap" because its rows are gone. Kept "Each SAC step cost 30–50× PPO’s compute." as the card’s own MUST-NOT caveat (SAC is not cheaper). Card 8’s table and paragraph carry the comparison. |
| cold10 | **adapted.** Deleted the calc block. Its numbers moved into the preceding prose, split for rule 9: "…with Card 4’s advantages read as soft Q values at α = 1, it gives Figure 6.2: shares of 4.2 / 11.4 / 84.4&nbsp;%. Its soft value, 2.170, beats greedy’s 2.000 and uniform’s 1.432." Uniform’s 1.432 is a Card 6 memory trigger, so it stays. The −1/0/+2 now live only in the figure’s legend. |
| cold11 | **adapted.** Calc block keeps setup, finals (UTD 10, UTD 1, with and without the file), the 2.5k head start and your rig’s critic, ensemble and UTD settings. Dropped the 5k, uniform and AWAC rows and both paragraphs. New paragraph: the proposed three sentences, plus one short caveat, "Only UTD 10 without the file lagged, cause not isolated." That row stays visible in the calc, and the primacy bias is named just above, so this guards the "lag caused by primacy bias" MUST-NOT. The warm-up is worded "learning began at 1,000 steps, not 5,000". |
| cold22 | **adapted.** "…SAC’s contains none, so its actor proposes actions instead, and the critics score them." I dropped "instead of weighting logged actions" because the sentence’s first clause already says AWR weights logged actions. The next paragraph no longer repeats "the actor proposes…, the critics score it" and starts "The gradient flows back through the proposed action into θ…". |
| cold23 | **adapted.** "\(\mathcal{M}\) the random pair of critics drawn for each minibatch’s target (its size, \(M\), is 2)". I wrote "each minibatch’s target" instead of "each target" to match the card’s prose ("two drawn at random for each minibatch"). |
| cold24 | **applied.** UTD cell: "20 (paper), 10 (Lab 5), about 2 per transition on your rig (measured, Field Guide §7.4.2)". |
| cold29 | **applied (first option).** Figure 7.2 left: "−110.6" → "110.6" and "LayerNorm: stays near −0.2" → "stays near 0.2", which matches the axis "size of the critic output \|Q\|". Note: `plans/figs/fig07_svg.py` lines 71–72 still print the signed labels. I did not edit it (out of scope). Fix it there before anyone re-runs insert_svgs.py on Card 7. |
| facts0 | **applied.** "One early session of your first working run (the cube task) was 99.1&nbsp;% interventions, a normal start (Field Guide §4.1.2, §16.5.3)." Verified: the 99.1 % appears in ch04 §4.1.2, and §16.5.3 gives 99 %. |

General rulings:
- **G4.** Grepped both cards for "window", "leaves", "inside its clip", "1 ± 0.2" and "muted". There were no matches before or after.
- **G5.**
  - Prose and table percents in both cards are now "N&nbsp;%": r06 90, 40/60, 84.4 (recall), 97–98 (recall); r07 50 (knob table), 99.1. This matches the calc blocks’ "N %".
  - SVG labels inside the figures keep "N%", because their generator scripts (fig06_svg.py, fig07_svg.py) are out of scope.
  - Neither card has "Monte-Carlo", "Ch 13" or 282,658.
- **G6.** Card 7 now gives 5–7 steps per second as a session average next to the actor’s 10 Hz.
- **G3.** Card 7 stays at 4 pages, and its rover box is shorter. Card 6 stays at 4 pages; its prose count rose 1,543 → 1,580, from the longer symbols line (coherence13) and the calc numbers moved into prose (cold10). No memory trigger was cut.
