# Fix F1 changelog: frontmatter, r00, r01, r02, r03 (2026-12-15)

Files edited: `frontmatter.html`, `r00-map.html`, `r01-rl-problem.html`, `r02-policy-gradients.html`, `r03-ppo-gae.html`, plus one dated line in `notes/rover-facts.md`. The checker reports no violations on r00-r03.

## Findings assigned to F1

- **coherence0**: applied. The r03 takeaway after Figure 3.1 now uses the proposed one-sided text: "Reuse the batch, weight by the ratio, and stop a good action’s push at a ratio of 1.2 and a bad one’s at 0.8; the penalty for moving the wrong way is never capped."
- **coherence8**: adapted.
  - The intent and wording are the audit's, but the label now runs over three SVG lines instead of two: "cousins: AWR tilts the data’s / policy by exp(Â/β), SAC tilts / a uniform base by exp(Q/α)". The proposed 49-character first line would have crossed the RLPD dashed line at x = 646. y = 167 was free.
  - The figcaption made the same blur ("AWR and SAC tilt toward exp(score / temperature)"). It now reads "AWR tilts the data’s policy and SAC a uniform base, both by exp(score / temperature)".
- **coherence9**: applied. The r00 lead now reads "…every algorithm card, 2 to 7, says where it sits on each thread it touches."
- **coherence10**: applied. r03 now says "cannot supply cheaply (Card 10)".
- **coherence14**: applied. Added "· \(\hat{A}\) an estimate of \(A\)" to r01's New list.
- **coherence17 (r00 part)**: applied.
  - "Monte-Carlo" became "Monte Carlo" (two places in thread 3).
  - The calc block now uses "84.4&nbsp;%" and "100&nbsp;%".
  - "Gentle Chapter 13" was already correct.
  - G5 in the rest of my files: the cover SVG's percentages now use 4.2&#160;% / 11.4&#160;% / 84.4&#160;%, and r03's rover calc uses "62&nbsp;%", "65.3&nbsp;%" and "76&nbsp;%".
  - None of my files contains 282,658.
- **coherence28**: applied. I deleted r03's two-sentence knobs lead. As G2 allows, the column headers "your runs (SB3 defaults, 8 envs)" and "Field Guide §3.4.5 / §3.6.1", plus the takeaway, still state the discrepancy plainly.
- **coherence29**: applied. I deleted the rsl_rl config sentence. The train box ends "…(Isaac Lab’s docs say to start there). More in Card 9."
- **coherence30**: applied, merged with coherence9. Both "Where to start" sentences are gone.
- **coherence31**: applied. The frontmatter paragraph's middle now reads "…Chapter 4’s three grasps (Card 2 sets it up): every method on the “push good actions up” line changes the same three probabilities, so the methods differ by numbers on one familiar example." Its first and last sentences are unchanged.
- **coherence6 (Card 2 part)**: adapted.
  - r02's train box now reads "…SB3’s A2C: the PPO API, with RMSprop, 5 steps per env per update and gae_lambda 1.0 by default. So its advantage is the return over up to 5 real steps, then V’s guess, minus V."
  - I wrote "up to 5" instead of "the 5-step return" because later steps in a 5-step rollout get fewer real rewards before V bootstraps. That matches r10's "up to 5 terms" (G1: correctness first).
- **coherence4 (Card 1 part)**: applied, per G6. The r01 table cell now reads "about 100k transitions per hour at 30&nbsp;Hz, if nothing goes wrong, and someone resets the scene", which is Field Guide §1.4.5's own wording.
  - The 30 Hz framing in the opening and in Figure 1.1 stays: it is Ch 1's.
- **cold9**: applied. I deleted the three-grasps calc block in r03. The sentence before it now ends "…that is why it is called pessimistic. Figure 3.1 shows it on the three grasps: a3’s push stops once it reaches 0.40, a ratio of 1.2."
- **cold15**: applied. The frontmatter now says "one card of about four pages". Cards 1-3 now render at 4 pages each.
- **cold16 (TOC entry and frontmatter sentence)**: adapted.
  - The TOC entry was added verbatim after Card 10: `<a href="#r10-cheat"><span class="toc-num"></span> The one-page cheat sheet</a>`. It resolves through the TOC's target-counter (p. 48 in today's mid-edit full render).
  - The frontmatter sentence reads "…the one-page cheat sheet at the end of Card 10 (it has its own line in the Contents)", not a hard-coded "(page 52)". Page numbers are moving under the cuts, and the TOC line stays correct automatically.
  - The render.js outline part is the editor's (G7).
- **cold17**: applied, as the same edit as coherence30.
- **cold18**: applied.
  - The r02 calc's opening lines are now "two episodes, returns 100 and 101, no baseline" / "the shared push (both up) is 69× the useful difference, and averages to zero" / "noise ÷ signal ≈ 69 → about 69² ≈ 4,800× more episodes for the same accuracy".
  - The 480,000 / 167-days line and the baseline line are kept.
  - The proposal said "replace the first three lines", but its replacement contained the noise ÷ signal line, so in effect lines 1-4 became three lines.
- **cold25**: rejected, per G2. The §1.4 table stays.
  - Cells trimmed: "function approximation, kept stable (Card 3)" became "stable function approximation (Card 3)".
  - The sim-to-real cell's image-resize detail stays: it is the book's own "startlingly narrow" example (ch01 §1.4.6).
- **cold28 (r03 part)**: resolved by the cuts. r03's "Knobs and failure modes" heading now sits with its table on p. 3. No h2 is stranded at a page foot in r00-r03 (all renders checked).
- **facts2**: applied. The card is unchanged. I added this line under the PPO section of `notes/rover-facts.md`: "Baseline PPO (SB3 defaults) median approx_kl per seed: 0.0062 / 0.0059 / 0.0061, so about 0.006 (F§4) (added 2026-12-15 by fix F1, audit facts2)". I checked the values against FACTS.md §4's Lab 1 grid table (lines 323-325).

## G4 sweep (one-sided clip): r03 phrasing changed

- "The window is 1 ± ε, with ε = 0.2" became "The clip width is ε = 0.2 in SB3".
- Figure 3.1: both shaded-band labels changed from "window" to "clip range". The caption is now one-sided: "a3 … gets Card 2’s push until a ratio of 1.2, then flat at 2.40", and "a1 … is pushed down until 0.8, then flat, but raising a1 costs in full". I dropped "Inside the window the slope is Â", which wrongly implied a flat objective below 0.8 for a3.
- "the ratio squashed into the window" became "the ratio clipped to between 0.8 and 1.2". "carry the policy outside the window" became "carry a ratio far past 1.2 or 0.8".
- The equation takeaway "gains stop at the window’s edge, losses never do" became "the gain from a move is capped, the loss from a wrong move never is".
- In the pitfall, "a window that wide almost never binds" became "a clip that wide almost never binds".
- A grep of my five files for window, leaves, inside its clip, "1 ± 0.2", 1&nbsp;± and muted is now clean. The one hit, r01's "leaves 0.002 of the prize", is about discounting.

## G3 length trims (padding and redundancy only; every memory trigger kept)

- **r03 (5 → 4 pages).** Besides cold9, coherence28 and coherence29:
  - The Figure 3.1 and Figure 3.2 captions were tightened; each had ended on a one-word line.
  - "The two Greek letters do different jobs…" became one sentence: "γ belongs to the problem, λ only to the estimator: with a young critic or a sparse reward, push λ up." γ's role is Card 1's.
  - Knob cells: "reuse of each batch, against drift from it" became "reuse of a batch, against drift"; "exploration, against early commitment" became "exploration, against committing".
  - The rover ratio toy, the GAE toy calc, both key equations, the rover box, the train snippet and the recall checks are unchanged.
- **r02 (stays at 4 pages).** The coherence6 sentence had pushed the Field Guide line onto a 5th page. To offset it:
  - I deleted the pitfall "All-positive returns, no baseline", which restates the 100/101 variance section just above.
  - "the TD error is quiet and biased. Card 3’s GAE is the dial between them" became "Card 3’s GAE is the dial between it and this TD error". The sentence before already says "quiet but biased".
  - Knob cells: "against the critic’s bias when it bootstraps" became "against the critic’s bias". I dropped "(SB3: per minibatch)" because the rover box already says it.

## Page counts (standalone renders, ports 9700-9703; frontmatter via a full-book render on 9704)

| card | before | after |
|---|---|---|
| r00 map | 2 | 2 |
| r01 | 4 | 4 |
| r02 | 4 | 4 |
| r03 | 5 | 4 (G3 target ≤ 4) |

The frontmatter is the cover, the how-to page and the contents page. In today's mid-edit full render (48 pages), Cards 0-3 sit on pp. 4-5, 6-9, 10-13 and 14-17. Each ends on its own Field Guide line, with no split figure and no stranded heading.
