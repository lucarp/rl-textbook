# Revise g3: Card 6 (r06-sac.html) and Card 7 (r07-rlpd.html)

Inputs: the writer's notes, the cold-reader review (C) and the technical review (T).

Result:

| card | checker | prose words | pages | port |
|---|---|---|---|---|
| r06 | `(no violations)` | 1,543 (was 1,417) | 4 (was 4) | 9566 |
| r07 | `(no violations)` | 1,500 (was 1,358) | 4 (was 4) | 9567 |

Every page was rendered and checked at 70 dpi, and the four changed figures were checked again at 150 dpi.

Both cards went to 5 pages once the fixes were in. I brought them back to 4 by cutting repetition, not content:
- tighter wording;
- one-line captions;
- a 2-line calc block before Fig 6.2, which repeats the figure;
- more compact SVG row spacing;
- `tbl compare keep` knob tables, so cells no longer wrap.

## Card 6 (SAC)

### Major

- **C symbols line / T symbols.** Replaced with the cold reader's line:
  - new: α, π\*, Z(s), and a_θ(s,z) = tanh(μ_θ + σ_θ ⊙ z), with z, σ_θ and μ_θ named;
  - μ_θ is called "Card 5's actor, now a centre";
  - 𝓗, 𝓗_targ and ã are removed;
  - a_θ is no longer listed as reused from Card 5.
- **C Fig 6.1 placement.** Moved after the two flip-flop paragraphs.
  - The SVG row now reads "SAC, α = 0.05".
  - The prose now says "the soft values (reward plus the entropy still to come)".
  - `fig06_svg.py` was edited and the SVG regenerated.
- **C "The same payment".** Split as proposed. The PPO sentence now ends "against SAC's 0.110".
- **C KL leash.** Replaced with the four-sentence version: entropy = KL charge from uniform; AWR charges from the data's policy.
- **C actor paragraph (line 132) and line 136.** Applied as two paragraphs, with one change.
  - I did not write "SAC has none to weight": SAC's replay does hold actions.
  - It now reads "AWR weights logged actions because its target contains the data's policy; SAC's contains none" (FG §6.4.5).
  - Line 136 now says "a flow-matching policy's log π is expensive, so SAC cannot train one cheaply (Card 10)". This merges T's normalizing-flow point.
- **C Mercator.** "Think of a Mercator map: the squash distorts sizes, and the correction is the scale bar. Without it the actor widens σ to look random…"
- **C+T recall 3.** The number left the answer. It now gives the mechanism, plus "97–98% of sampled action components sat beyond ±0.99 by 30k steps".
  - The 17.0 % now appears only in the rover box, as "17.0 % [12.4, 22.8] 2 seeds × 30k only". It is not compared with the 300k headline.
- **T rover calc, SAC vs PPO.** Now "SAC 23.3 % [17.3, 30.7] seeds 10 / 22 / 38" and "PPO 6.0 % [3.2, 11.0] seeds 2 / 6 / 10", on two lines, with the later steps on a "later" line.
- **T α = 1 claim.** Now "At α = 1 it did not learn; plausibly, entropy worth up to 121.2 per episode outbid the +100 goal." Short, but it keeps "plausibly" and the verified "up to 121.2 > +100".

### Minor

- **T 2 mm** is marked "(an illustration; your rig does not run TD3)".
- **T 93–98 %** is split into "93–94 % by 10k, 97–98 % by 30k".
  - Declined: "(0.3–3.5 % with it)". That number is not in `notes/rover-facts.md`.
- **T α = 0 wording:** "on two seeds".
  - "dense-reward task" was left out, for space. That phrase is not in rover-facts' wording either.
- **T recall 1:** the answer is now two sentences, "…σ shrinks to zero. Only paying α per nat inside the return stops it."
  - Declined: "(σ\* = √(α/2) on the toy)". That toy is not on this card, so the formula would need decoding.
- **C thermostat:** applied, in compressed form. Target entropy is "a floor in nats"; α is "lower when more random than the floor, higher when less"; "each reading is one noisy sample, and the policy answers with a lag".
- **C Fig 6.2 label and caption:**
  - The SVG label now reads "best policy, ∝ exp(Q/α)".
  - The caption is now one line: "…the exp(Q/α) policy trades a little Q for half a nat and scores highest."
  - The figure was compacted (viewBox 196 → 170) and its row spacing re-checked at 150 dpi.
- **C grasps as Q:** "with Card 4's advantages −1, 0, +2 read as soft Q values".
- **C knobs table:**
  - "learned; starts at 1.0 (SB3 `ent_coef="auto"`), at 0.01 on your rig";
  - "−(action dims) for SAC and SB3; half that for RLPD and LeRobot; −2 on your rover".
- **C σ and "lower slow critic":** both applied.
- **C train box:** "On the rover, swap in your env (Card 9); Lab 4 was hand-written, so an SB3 run is a fresh comparison."
  - Card 9 does show the two-line env swap.
  - The blank line inside the snippet was removed. The code is otherwise identical to `sb3_sac_pendulum.py`.
- **Also:**
  - Fig 6.1 was compacted (viewBox 212 → 184; the last flip-flop line was cut to "The bottom row keeps testing both sides.") and given a one-line caption.
  - The calc block before Fig 6.2 is now 2 lines (weights → policy; the three soft values).
  - Recall 2 is shortened to one line. It keeps the point that the toy's data policy happened to be uniform.

## Card 7 (RLPD)

### Major

- **C+T orphan "Half is not magic".** Now "The exact half is not critical: RLPD 'is not very sensitive to sampling proportion'. But the rule alone, bolted onto plain SAC, 'does not yield strong performance'; it needs the hardened critic below." Both quotes were checked against FG §7.1.3.
- **C four threads plus AWAC.** Inserted as proposed. Judge: "an ensemble of critics with LayerNorm (next section)".
- **C rover, uniform buffer.** Added:
  - calc line: "uniform one buffer, UTD 1: 40.3 % [34.9, 46.0] vs 44.7 % (p = 0.21)";
  - prose: "The logged file was the big buffer, so one uniform buffer starved your own rows instead (13 of 256 at 10k): symmetric sampling fixes the share both ways."
- **C eviction vs outcome / T cube caveat.**
  - Eviction is its own paragraph: "Once, the demos were lost. …"
  - Outcome: "Across the whole lift run, 39 of 63 low-input episodes reached the reward. That count comes from the training buffer, not a held-out test, with the cube's start roughly fixed."
- **T head start.** The calc now gives 22.7 % [16.7, 30.0] (32 / 12 / 24) and 32.0 % [25.1, 39.8] (42 / 36 / 18), each "without 0 %". The prose keeps the warm-up confound.
- **T / C AWAC line.** Moved into the calc: "AWAC, Lab 3 58.3 % [52.7, 63.8] 50k offline updates + 100k online". RLPD's 50k is on the setup line, so both budgets are visible. The prose keeps "honest surprise … not like for like".
- **Beyond the findings: all finals now carry intervals.** The "±5–6 points" convention is replaced by a 2 × 2 with intervals: 45.0 [39.5, 50.7] (47 / 40 / 48), 35.3 [30.1, 40.9], 44.7 [39.1, 50.3] and 45.7 [40.1, 51.3].
  - These intervals and the head-start values come from FACTS.md (Lab 5 tables, about lines 1473–1477 and 1550–1551).
  - I added them to `notes/rover-facts.md` in one dated line, so the chain stays rover-facts → card.

### Minor

- **C 99.1 %:** "One early session was 99.1% interventions, a normal start (Field Guide §16.5.3)."
  - It no longer says "cube session"; FG §4.1 says "one early session of your first working run".
  - "Of your first working run" was dropped to fix a one-word widow at the page break.
  - The takeover sentence is "each takeover goes to both buffers with the executed action, and your Y button is the reward".
- **C+T UTD definition.** Symbols line and prose now say "critic updates per environment transition". The reuse sentence was split for number discipline: "…sampled about 5,000 times on average. At UTD 1 it would be 256."
- **C bill:** "The actor's loss is Card 6's, but on the mean of all ten critics. The bill: 10 critics × UTD 20 = 200 critic updates per robot step." The opening "Read it aloud:" was dropped for fit.
- **C pitfall M = 1:** took option 1. It now reads "Resumes keep the checkpoint's config. Command-line changes may not apply; check the logged `offline_replay_buffer_size`."
  - The resume check therefore moved out of the train box.
  - The "pseudocode" item is shortened to "Entropy sign and Polyak weight misprinted"; "follow the code" was dropped for fit.
- **T utd_ratio (train box):** "Its `utd_ratio` counts critic steps per learner call, so measure updates per collected transition yourself."
- **C+T Fig 7.2:**
  - Caption: "Left: an untrained two-layer ReLU critic's output at input scales 1 to 1,000, without and with LayerNorm. Right: how far the min over M critics with independent, unbiased errors sits below the truth."
  - Axis labels: "input scale, along one direction" and "bias, in units of one critic's error".
  - Layout bug found in render: Paged.js split the right panel's rotated axis label off onto the next page. `fig07_svg.py` now emits that label early in the SVG, and the figure renders whole.
- **C Fig 7.1 label:** "128 at 1,913 online (equal sizes)".
- **C symbols:** added 𝓑, M (2) and 𝟙[backup]; 𝓜 is now "the random subset of size M (2)".
- **C rig table split:**
  - The table is `tbl compare keep`, cut to four rows.
  - "Prior buffer" is covered by "each takeover goes to both buffers"; "reward" is now "your Y button is the reward" in the prose.
  - The whole table now sits on page 3.
- **C "Its own":** "SAC's own real-robot results needed 160k to 300k steps."
- **T flow line:** "A flow-matching policy's log π costs an integral along its sampling path, so RLPD cannot train one cheaply (Card 10)."
  - "Gentle §10.5" was dropped for fit; Card 10 carries that pointer.
  - Recall 3 now says "flow-matching".
- **T knobs entropy cell:** "corridor-and-room effect vs worse sparse-task results (paper's evidence)". The knob table is now `tbl compare keep`, with the cells shortened.

## Files touched

- `r06-sac.html`, `r07-rlpd.html`.
- `plans/figs/fig06_svg.py`:
  - Fig 6.1 relabelled and compacted (viewBox 184);
  - Fig 6.2 relabelled and compacted (viewBox 170).
- `plans/figs/fig07_svg.py`: Fig 7.1 label; Fig 7.2 axis labels; rotated label moved early in the SVG.
- SVGs regenerated into `/tmp/claude-1000/s/282169807891/scratchpad/refresher/g3svg/`, then inserted with `plans/figs/insert_svgs.py`. The `<!--SVG:…-->` markers are kept.
- `notes/rover-facts.md`: one added line, with Lab 5 intervals and per-seed values from FACTS.md.
- No builder CSS changes. The existing `table.tbl.compare.keep` was enough.
