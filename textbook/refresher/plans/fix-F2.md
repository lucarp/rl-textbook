# Fix F2: r04-awr-awac.html, r05-offpolicy-td3.html (2026-12-15)

Checker: r04 1,481 words, no violations; r05 1,446 words, no violations.
Pages (rendered alone with `build_refresher.py --only`): Card 4 went from 5 to 4 pages and Card 5 from 5 to 4 (G3 target ≤ 4).
No figure is split and no heading is stranded. Both last pages are 80–95 % full.

## Assigned findings

- **coherence1** (r05 takeaway "everything older is muted"): **applied**, using the proposed text verbatim. The same one-sided reading also goes into recall Q1: "when PPO cannot?" … "so its push is turned down or muted".
- **coherence4, Card 4 part** (48.6 h without its rate): **adapted**, following G6. The text now reads "One PPO run of a million steps on your rig, at 10 Hz plus a 15-second reset per episode, would cost about 48.6 hours of arm time." I dropped "every 20-second episode" to keep the sentence at 3 numbers (rule 9). The arithmetic was checked against FG §4.1: 5,000 × 35 s ≈ 48.6 h.
- **cold14** (same sentence): **applied** through the coherence4 wording above. It gives the rate and the reset, and says "of arm time".
- **coherence17, r04 part**:
  - **applied**: every prose percent is now `&nbsp;%` (9 %, 84.4 % ×2, 78 %, 69 %);
  - **applied**: "Gentle §12.3 and Ch 13" now reads "Gentle §12.3 and Gentle Chapter 13";
  - **no change needed**: "Monte Carlo" already had no hyphen.
  - For G5 consistency r05 got the same change (80 %, 100 %, 84.4 %, 16 %).
  - The SVG bar labels (e.g. "84.4%") are left as drawn. They are figure text, and a space would crowd the bars.
- **coherence33** (changed by G2): **applied as ruled**. The action_noise warning now appears exactly twice: once in the pitfall box (unchanged) and once in a shorter code comment, "# no exploration noise unless you pass action_noise".
  - The knobs takeaway is now "Store only `terminated`, compute y without gradients, and watch Q against real returns."
  - Recall Q3 is now "Name TD3's three fixes and what each one guards against", with each fix paired with the error it targets. The card still has three recall items.
  - The knob table's SB3 default cell "None" stays: it is a value, not a repeated warning.
- **cold7** (282,658 vs 182,658): **applied** verbatim. The text reads "282,658 env steps (100k to train the collector, plus the 182,658 it logged)", which matches rover-facts.md (F§6.2 item 6).
- **cold8** (Card 4's 9-line calc repeated Figure 4.1): **applied**. The calc is now one line: "best over worst: 7.389 / 0.368 ≈ 20 : 1 at β = 1; 1.492 / 0.819 ≈ 1.8 : 1 at β = 5". I used ≈ because the ratios are 20.08 and 1.82.
  - The takeaway that repeated those numbers a third time is reworded: "AWR is BC with one positive weight per frame, and β sets how much louder the best frame speaks."
  - The toy numbers (weights and shares) stay in Figure 4.1, the thread paragraph and recall Q1.
- **cold12**: **applied**. I removed `a_θ(s, z)` from the symbols line. The pathwise sentence now reads "writes the sample as mean plus spread times fixed noise". z stays, as the TD3 target uses it. Inline TeX went from 19 to 16.
- **cold13**: **applied**, close to the proposed prose. The calc and its paragraph are replaced by: "You did not run TD3, but Lab 4's SAC tested its first fix, probing Q against the soft return that followed. From 40k steps on, one critic overestimated by at least +52.9 at every check; two critics stayed at or below +9.5. Later, two critics leaned the other way (mean −19.3), as the coin flip's minimum predicts, though the lab did not isolate the cause."
  - I kept a short clause that defines the probe.
  - It respects the rover-facts MUST-NOTs (F§8.13): it does not say one critic "makes SAC fail", gives no success cost, and does not call two critics unbiased.

## G4 sweep (one-sided clip)

- The r05 problem paragraph said "far outside PPO's window of 0.8 to 1.2". It now reads: "PPO stops pushing a bad action down once its ratio reaches 0.8, so with a negative advantage this one is muted completely. With a positive advantage it has moved the wrong way, a loss the clip never caps, but the ratio turns its push down to 16 % volume."
- After the edits, grepping both files for window / leaves / inside its clip / 1 ± 0.2 / muted finds "muted" only for the negative-advantage case below 1 − ε, which is correct. The other terms do not appear.

## G3 length cuts (redundancy and padding only; no memory trigger touched)

Card 4:
- I dropped "Set every weight to 1 and this is BC exactly". It repeats the β → ∞ sentence and the underbrace.
- The Figure 4.2 caption is cut to one line, because the figure's own labels carry the rest.
- I tightened one sentence in the three-grasps paragraph.
- The pitfall lost its weight-cap sentence (the knob table row says it) and its 3.7 % (the rover table has it).
- I merged the AWAC paragraph that restated "trained on every transition".
- The knobs takeaway is now one line.
- The train box no longer has the CORL file pointer, since Card 9 covers CORL's AWAC files ("read it next to Card 4").

Card 5:
- The breath is now 3 lines instead of 4, with the same two sentences' content.
- The Figure 5.1 and 5.3 captions are now one line each. The figures carry the setup and every value.
- The prose before Figure 5.2 no longer restates 87 / 42 / 4; the figure shows them and the "22×" stays in the text.
- In the coin-flip prose, the setup line already in the figure title is cut. The "second critic" sentence still gives 5.00 / 4.75.
- Two takeaways are now one line each.
- The "Fix 3" plain box is now a plain paragraph with a bold lead and the same content. It still has "climbs critic 1 only", which the cheat sheet relies on (cold1).
- In the knob table:
  - the header is "SB3", since the version is in the train box;
  - the cells are shorter;
  - the paper's per-env warm-up aside "(10,000 on HalfCheetah, Ant)" is gone;
  - the train box's "(the paper used 1,000)" is gone, because the table has it.

## Kept as is (noted)

- Card 5, end of page 1: "…Use a slow copy φ̄:" sits at the bottom of the page, and its one-line display equation opens page 2. This is an ordinary paragraph break, not a heading or a figure. Fixing it would mean cutting the home toy's prose.
- Card 4, page 1: about 20 % stays empty, because Figure 4.1 is kept whole on page 2.
