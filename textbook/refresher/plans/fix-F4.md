# Fix F4: r08, r09, r10 (2026-12-15)

Files edited: `r08-side-by-side.html`, `r09-libraries.html`, `r10-bridge-cheatsheet.html`.
Checker: all three report no violations (r08 1,519 words, r09 2,229, r10 1,568).
Pages (standalone renders, ports 9730–9732):
- Card 8: 4 → 4. The last page is about 45 % full, holding the matched-steps table, its one home per cold6.
- Card 9: 8 → **6** (G3 target ≤ 6).
- Card 10: 3 → 3. The cheat sheet is exactly page 3, with its h2 at the top of the page.

None of the cards has a split figure or a stranded heading.

## Findings

| id | outcome |
|---|---|
| coherence2 | **applied.** Item 1 deleted (with coherence20). G4: also dropped "inside the clip" from the PPO cell of r08's second table. |
| coherence5 | **applied.** TD3 row now uses Card 5's form: \(a' = \mu_{\bar\theta}(s') + \mathrm{clip}(\sigma_{\text{sm}} z, -\kappa, \kappa)\), with \(\min_{j=1,2}\) as in Card 5. \(a_{\text{low}}, a_{\text{high}}\) removed from the symbols line. |
| coherence7 | **applied, merged with cold21.** "Part III adds a third temperature and a dial: … That dial is β in the π*0.6 paper, α in LeHome's and g in Gentle §13.5, so read each letter by its source." g is checked against Gentle §13.5. |
| coherence11 | **applied.** The BC cost cell reads "the log only: 282,658 env steps". |
| coherence12 | **applied.** Figure 8.1 now asks "Cheap simulation, envs in parallel?". |
| coherence17 (r08/r10) | **applied.** r08: "Monte-Carlo" → "Monte Carlo" (2 cells). r10: "Gentle §12.3, Ch 13" → "Gentle §12.3, Chapter 13". Percents were already "&nbsp;%" in both cards. |
| coherence18 | **applied, merged with cold4.** The three SB3 train boxes and the TD3-noise takeaway are gone. They are replaced by "The PPO, SAC and TD3 smoke tests are the Train it boxes of Cards 3, 6 and 5, run on CPU with SB3 2.9.0 … RL Zoo's tuned budgets are …", split so that each sentence has at most 3 numbers. The h2 is renamed "Snippets that ran". The new takeaway does not repeat the TD3 warning: "A smoke test proves the call path, not the settings." "The SAC box" now reads "Card 6's SAC box" in the TQC list item and in the `gym.make` sentence. |
| coherence19 | **adapted (cold5's wording).** The proposed sentence had 6 numbers (rule 9 caps prose at 3). Now: "For PPO, Card 3's knob table sets the Field Guide's worked settings (4 epochs, minibatch 512, entropy 0.01) beside SB3's defaults, which your `train_rover.py` and Lab 1 ran. Neither is wrong; know which one a result came from." The calc block is deleted. SB3's values stay in the defaults table below. |
| coherence20 | **applied.** Items 1, 5 and 6 deleted, and the takeaway replaced with the proposed text. |
| coherence21 | **applied, adapted.** The "Going online…" paragraph is deleted. The three post-table paragraphs are merged into one, and the long second sentence is split to keep 3 numbers or fewer. The "16.7 h" figure and the "one robot, not eight envs" paragraph are dropped. Both MUST-NOTs stay: not more sample-efficient in general, and not cheaper (30–50× compute). |
| coherence22 | **applied.** Deleted the caption sentence, the table-row sentence and the JAX h3. Appended "The official RLPD (frozen since 2023) and HIL-SERL (built for a Franka) are JAX: read them beside Field Guide §7.3 and §7.4.3, but don't port your rig to them." to the matrix paragraph. It is shortened to stay at 30 words or fewer. Also deleted the situation table's "The official HIL-SERL is JAX and built for a Franka", now said once. |
| coherence23 | **applied.** The pitfall box keeps only the timeout sentence, retitled "One trap the table cannot show". |
| coherence24 | **applied.** The proposed 37-word sentence is split in two: "…; your lift config does both. They also suggest `policy.storage_device` "cuda" if GPU memory allows." |
| coherence25 | **applied.** SB3: "(it also has DQN)". d3rlpy: "BC, CQL and TD3+BC besides the matrix's methods" (BC kept because the matrix has no BC row). TorchRL: "(it also has CQL and TD3+BC losses; none for AWAC)". Both CleanRL sentences deleted. |
| coherence26 | **applied.** Deleted the `actor_loss` sentence and the table row's own-venv sentence. The d3rlpy note and Figure 9.1 keep the venv warning. |
| coherence27 | **applied.** |
| coherence32 | **applied.** The one-sided rule now lives in the gate answer. Item 2 keeps the three-grasps sentence. |
| coherence34 | **applied.** Intro paragraph deleted and caption trimmed as proposed. |
| cold1 | **applied (G8 wording).** TD3 idea: "actor climbs critic 1; the target believes the lower of two". |
| cold2 | **applied.** Added a 7th column, "Flow policy?", with the proposed values, and replaced the In-one-line. Column widths: 9/15/32/8/14/13/9 %. |
| cold4 | **applied** (see coherence18). |
| cold5 | **applied** (see coherence19). |
| cold6 (r08 part) | **adapted.** Both paragraphs are replaced by one: "The one causal result is Card 4's ablation: with Monte Carlo advantages instead of its Q critic, offline AWAC fell from 54.0 % to 34.0 %, about AWR's level. On this dataset, the judge made the difference." The two Lab 3 numbers (a memory trigger) are kept so the reader can check "AWR's level" against the ladder. The matched-steps table stays on Card 8. |
| cold19 | **applied** (same as coherence11). |
| cold20 | **applied.** "on its running toy, an arm and a mug" (checked against Gentle Ch 12). |
| cold21 | **applied** (merged into coherence7). |
| cold26 | **applied.** Appended to Figure 9.1's caption: "A diffusion or flow policy, Figure 8.1's first answer, is Part III's business: no library here trains one with RL." |
| cold27 | **applied.** The situation table is now `compare keep`. Text before it and its cells were trimmed so that the table and its takeaway fit on Card 9's first page (before, keep pushed the table to page 2 and left a third of page 1 empty). |
| cold30 | **applied.** "Phase 1 (c), first part:" / "Phase 1 (c), second part:". |
| facts1 | **applied** verbatim: "from 128 of 256 (at 1,913 online frames) to 8.5 by the end of your lift run". |
| G8 | **applied.** The cheat sheet is ONE page, and its h2 keeps `id="r10-cheat"`. Shortened cells: "Train with" (JAX rlpd ref dropped since Card 9 has it; "docs only"; "no library"; "(untested)") and "Main knob" (TD3's target-noise 0.2/0.5 moved to the symbols line; RLPD "min of 2"). `--beta inf` is wrapped in `nobr`. |
| G4 | grep for window / leaves / inside its clip / 1 ± 0.2 / muted is clean. The only hit is r09's "config leaves the values to each task", which is not about the clip. |
| G5 | r08's rover intro now explains 282,658: "The log behind BC, AWR, AWAC and RLPD cost 282,658 env steps: 100k to train the collector, plus the 182,658 it logged." Monte Carlo and Chapter 13 are fixed (above). |

## Extra G3 cuts in Card 9 (8 → 6 pages; padding and repeats only, no memory trigger)

Every cut removes a repeat of something the card already says elsewhere (breath, table, matrix, code comments or recall checks), or a minor detail:
- **Intro, lead and caption:**
  - "lookup page, not a lesson" sentence merged into the intro.
  - Lead "Start from your situation… / Figure 9.1 asks…" deleted: the breath says it.
  - Caption drops "(demos, interventions, logs)" and "Whatever falls through lands on SB3": the box label and the breath say it.
- **Situation table:** cells trimmed; the takeaway now fits on one line.
- **Matrix:**
  - Intro is now one sentence.
  - Cells shortened: "SAC; TQC, CrossQ", "both, in each", "RLPD-style learner", "your Lab 2", "your Lab 5; official (JAX)".
  - "Two gaps stand out" and "…best AWR reference you have" dropped: the takeaway and recall Q2 say it.
- **Library notes:**
  - "Each note says…" deleted.
  - SB3: paragraph compressed; install block cut from 7 to 5 lines (venv version folded into a comment, the `[extra]` note dropped).
  - CleanRL/CORL: the "old PyPI / not on PyPI" sentences dropped; the situation table and the code comment say it.
  - LeRobot: the configs path is folded into the code comment.
  - Isaac Lab: the skrl sentence dropped (the matrix lists it); version paragraph merged.
  - Playground: the Brax/JAX sentence compressed (the JAX-speed row says it).
  - d3rlpy: the `lam` paragraph compressed.
- **Defaults:** "Cards 3, 5, 6 and 7 say what each knob trades" dropped.
- **Snippets:** list items shortened.
- **Own code:**
  - Intro trimmed: the SB3-in-Lab-2 clause and the policy-class sentence.
  - The two gap paragraphs merged.
  - Rover box: the GPU-hiding sentence dropped.
  - Takeaway now fits on one line.
  - Lab table: `your&nbsp;PyTorch`.
- **Field Guide line:** compressed.

Card 8 also merges its two table leads into one line before the first table, so no lead sentence is stranded at the foot of page 1.

## Process note

`build_refresher.py --help` is not a help flag: my first call ran a full build. It overwrote `textbook/rl-field-guide-part1-2-refresher.pdf` and `build/refresher-book.html` with the mid-fix state (52 pages, port 9291). Both files are regenerable, so rebuild the full book after all fixers finish.
