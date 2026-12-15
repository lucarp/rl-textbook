# coherence

I read every card in order, frontmatter and r00 through r10. Most of the book agrees with itself. The three-grasps numbers (4.2/11.4/84.4, 0.40 at ratio 1.2, 2.40, 24.7/30.2/45.1) match everywhere. So do the claim that AWR tilts the data's policy while SAC tilts a uniform base, the Lab 3 ablation (34.0 vs 54.0), the per-method log π requirements, the three temperatures, the rover numbers and MUST-NOT rules, every "Card N" and figure reference, and every Gentle § reference (checked against the gentle h2 titles; Figure 12.7 and β = 0.5 in Ch 12 exist).

Problems found:
- **1 critical:** r03's takeaway says each sample pushes "until its ratio leaves the window". That is the two-sided clip phrasing the brief bans.
- **5 major coherence issues:**
  - r05's takeaway says old data is all "muted".
  - r08 says PPO reuses a batch "only inside its clip window".
  - r07 defines UTD as critic updates per transition, then counts "200 critic updates per robot step".
  - Cards 1, 4 and 7 give three different rates for the same arm.
  - r10's TD3 and A2C equations don't match the cards' equations.
- **Several minor issues:** symbols lines, wording and formatting polish.

On redundancy, the 18 cut candidates below (none touches a toy number, rover box, key equation or recall check) save about 950–1,050 prose words. That still leaves the book near 16.6k against the 13k ceiling. Removing repetition alone cannot close the gap; the biggest remaining sources are r09's beyond-the-book library notes (Isaac Lab, Playground) and the length of each card's own sections.

## coherence0 [critical] r03-ppo-gae.html
- location: takeaway after Figure 3.1: "let each sample push only until its ratio leaves the window"
- problem: This is the two-sided clip story the brief forbids, and it is wrong. A good action whose ratio has fallen below 0.8 has 'left the window', yet the min keeps its full push. A takeaway is what the reader remembers. Every other card states the one-sided rule: r00, r03's breath and clip takeaway, r08 item 3, and r10's item 2 and gate answer.
- fix: Replace the takeaway with: "Reuse the batch, weight by the ratio, and stop a good action’s push at a ratio of 1.2 and a bad one’s at 0.8; the penalty for moving the wrong way is never capped."

## coherence1 [major] r05-offpolicy-td3.html
- location: takeaway: "everything older is muted, then thrown away"
- problem: This contradicts the card's own paragraph two lines up: at ratio 0.162 a positive-advantage sample 'speaks at 16% volume', and only a negative one is muted. Calling everything muted erases the one-sided clip that Card 3 teaches.
- fix: Replace with: "PPO learns only from data its current policy could have produced; older samples are turned down or muted, then thrown away."

## coherence2 [major] r08-side-by-side.html
- location: differences item 1: "reuses a batch only inside its clip window"
- problem: This reads as a two-sided hard constraint. r03 says the clip is 'an incentive, not a constraint' and is one-sided. Item 3 of the same list states the rule correctly.
- fix: Cut item 1 (see the redundancy finding for r08). If it is kept, replace its second sentence with: "PPO collects new data for every update and reuses each batch for a few epochs, the clip stopping each sample’s push at the window’s far edge."

## coherence3 [major] r07-rlpd.html
- location: "The bill: 10 critics × UTD 20 = 200 critic updates per robot step."
- problem: The card defines UTD as 'critic updates per environment transition' (symbols line and UTD section), so a critic update here means 20 per step. Two sentences later '200 critic updates per robot step' uses the same words for a different count. r06 ('updates per step'), r08 ('10 updates per step') and r10 ('many updates per step') all use the UTD meaning.
- fix: Replace with: "The bill: UTD 20 × 10 critics = 200 single-critic gradient steps per robot step."

## coherence4 [major] r04-awr-awac.html; r07-rlpd.html; r01-rl-problem.html
- location: r04: "One PPO run of a million steps on your rig would cost about 48.6 hours"; r07: "At your rig’s 5–7 steps per second"; r01: "about 100k transitions per hour on a real arm"
- problem: Three different rates are given for the same arm, and nothing reconciles them. r01 says your SO-101 decides thirty times a second and an arm yields about 100k transitions an hour. r04's 48.6 h silently assumes the rig's 10 Hz plus 15-s resets. r07 says 5–7 steps per second, about 18–25k an hour. Each is the book's own number (Ch 1 at 30 Hz, §4.1 at 10 Hz, §6.7/§7.4.2 as a session average), but read side by side they look contradictory.
- fix: Keep the toys and add the missing qualifiers. r04: "One PPO run of a million steps on your rig, at its 10 Hz with a 15-second reset after every 20-second episode, would cost about 48.6 hours of arm time." r07: "At the 5–7 steps per second your rig averages over a session (its actor runs at 10 Hz; resets and pauses take the rest), 160k steps is 6.3–8.9 hours of the arm moving." r01 table cell: "about 100k transitions per hour at 30 Hz, if nothing goes wrong, and someone resets the scene".

## coherence5 [minor] r10-bridge-cheatsheet.html
- location: TD3 row: "a' = clip(μ_θ̄(s') + clip(σ_sm z, −κ, κ), a_low, a_high)"
- problem: The cheat sheet's TD3 equation adds an outer clip to the action box that r05's key equation does not have; r05 says it only in words. That breaks 'the cheat sheet matches each card's one equation', and it adds two symbols (a_low, a_high) used nowhere else.
- fix: Use r05's form: \(a' = \mu_{\bar\theta}(s') + \mathrm{clip}(\sigma_{\text{sm}} z, -\kappa, \kappa)\). Delete "· \(a_{\text{low}}, a_{\text{high}}\) the action box’s edges" from r10's symbols line.

## coherence6 [minor] r10-bridge-cheatsheet.html
- location: A2C row: "Â_t = Σ_l γ^l δ_{t+l}, up to 5 terms"
- problem: No card shows this equation. Card 2 gives only the one-step δ_t, and its train box says 'gae_lambda 1.0' without spelling out what that means for the advantage.
- fix: In r02's train box, after "with 5 steps per env per update, <code>gae_lambda</code> 1.0", add ", so its advantage is the 5-step return minus V,". Keep the r10 cell.

## coherence7 [minor] r10-bridge-cheatsheet.html
- location: item 7: "Part III adds two more: the flow’s noise temperature"
- problem: The heading promises 'Three temperatures and a dial', but 'adds two more' reads as four temperatures. It is the one place where the sampling temperature and the RECAP dial could blur together. The Gentle edition also names the dial g (§13.5), which the card does not mention.
- fix: Replace with: "Part III adds a third temperature and a dial: the flow’s noise temperature sets how wide its starting draw is (tuned to 0.7–0.9), and RECAP’s dial sets how hard to ask for “good”. That dial is β in π*<sub>0.6</sub>, α in LeHome and g in Gentle §13.5, so read each letter by its paper."

## coherence8 [minor] r00-map.html
- location: Figure 0.1 dashed label: "cousins: AWR’s exp(Â/β) and SAC’s exp(Q/α) tilt the same way"
- problem: 'Tilt the same way' blurs the distinction the book insists on: AWR tilts the data's policy, SAC tilts a uniform base (r00 thread 1, r04, r06 and the r06 recall check).
- fix: Change the two SVG lines to "cousins: AWR tilts the data’s policy by exp(Â/β)," and "SAC a uniform base by exp(Q/α)".

## coherence9 [minor] r00-map.html
- location: "every later card says where it sits on each"
- problem: This is not true of Cards 1, 8, 9 and 10, and only Cards 3, 4, 6 and 7 have an explicit 'On the threads' paragraph.
- fix: Replace with: "every algorithm card, 2 to 7, says where it sits on each thread it touches."

## coherence10 [minor] r03-ppo-gae.html
- location: "needs the exact log π that a flow-matching policy cannot supply (Card 10)"
- problem: r02, r06, r07 and r10 all say the log π is expensive ('cannot train one cheaply'). Only r03 says it cannot be supplied at all.
- fix: Replace with: "needs the exact log π that a flow-matching policy cannot supply cheaply (Card 10)."

## coherence11 [minor] r08-side-by-side.html
- location: ladder table, BC row cost cell: "the log only"
- problem: BC and AWR used the same log, but AWR's cell gives its cost ('the log only: 282,658 env steps') and BC's does not, which makes BC look cheaper.
- fix: Set BC's cell to "the log only: 282,658 env steps", or set both to "the same log (282,658 env steps)".

## coherence12 [minor] r08-side-by-side.html
- location: Figure 8.1 node: "Cheap simulation, many envs in parallel?" → "SB3 on a few CPU envs"
- problem: The question asks about many parallel envs, and the answer offers 'a few CPU envs'. r09 puts the rover's 8 envs under 'a few'.
- fix: Change the question text to "Cheap simulation, envs in parallel?".

## coherence13 [minor] r06-sac.html
- location: symbols line: "Reused (Card 5): critics \(Q_{\phi_j}\), slow copies"
- problem: The actor key equation uses \(\mathcal{D}\), \(J_\pi(\theta)\) and \(\mathcal{N}(0, I)\), and none of them is on the symbols line. Also, \(z\) and \(a_\theta(s,z)\) were introduced on Card 5 but are listed here as new.
- fix: Add: "· \(\mathcal{D}\) the replay buffer · \(J_\pi\) the actor’s loss". Move \(z\) to Reused (Card 5) and describe \(a_\theta(s,z)\) as "Card 5’s sample, now squashed by tanh".

## coherence14 [minor] r01-rl-problem.html
- location: "A hat marks such an estimate: \(\hat{A}\)."
- problem: Â is introduced in prose but missing from r01's symbols line, yet r02's symbols line says 'Reused: … \(\hat{A}\) … (Card 1)'.
- fix: Append to r01's 'New:' list: "· \(\hat A\) an estimate of A".

## coherence15 [minor] r09-libraries.html
- location: defaults table: "0.99; τ 0.005" (SAC, TD3 and LeRobot columns)
- problem: r02 defines τ as one sampled episode, and r05 switched to \(\tau_{\text{targ}}\) to avoid exactly this clash. r09 uses a bare τ for the target-copy rate.
- fix: Write "tau 0.005" (the SB3 argument name) or "τ<sub>targ</sub> 0.005" in all three cells, and "γ; λ and clip, or tau" in the row label.

## coherence16 [minor] r06-sac.html
- location: knob table row: "updates per step | data reuse vs overfitting | 1 (Card 7 raises it)"
- problem: The knob name differs from the UTD definition Card 7 gives for the same quantity.
- fix: Rename the knob to "critic updates per env step (UTD)".

## coherence17 [minor] r00-map.html; r04-awr-awac.html; r08-side-by-side.html; r10-bridge-cheatsheet.html
- location: r00 calc "4.2 / 11.4 / 84.4 %" vs r04 "84.4% on a3"; r00 "Monte-Carlo return" vs r04 "Monte Carlo return"; r04 "Gentle §12.3 and Ch 13" vs r00 "Gentle Chapter 13"
- problem: The same terms are written differently across cards: the percent spacing, 'Monte-Carlo' vs 'Monte Carlo', and 'Ch 13' vs 'Chapter 13'.
- fix: Pick one form of each and apply it everywhere: "84.4&nbsp;%" in prose and calc blocks, "Monte Carlo" (no hyphen, the majority form), and "Gentle Chapter 13".

## coherence18 [major] r09-libraries.html
- location: h2 "Three snippets that ran": "These ran on CPU, with SB3 2.9.0 from your rover venv."
- problem: Redundancy: the PPO, SAC and TD3 boxes repeat the Train-it boxes of Cards 3, 6 and 5 almost character for character, and the section's takeaway repeats the TD3 action-noise warning yet again. The cut is safe because the per-card snippets stay.
- fix: Replace the three train boxes and the takeaway with: "<p>The PPO, SAC and TD3 smoke tests are the Train-it boxes of Cards 3, 6 and 5. They ran on CPU with SB3 2.9.0 from your rover venv. Each trains for 2,000 steps on Pendulum, which proves the call path and nothing more; RL Zoo’s tuned Pendulum budgets are 20,000 steps for SAC and TD3, and 100,000 for PPO with 4 envs.</p>" Keep the 'Three more ran' list. In 'Your own code is a library too', change "the SAC box’s <code>gym.make</code> line" to "the <code>gym.make</code> line of Card 6’s SAC box". Saves about 100 prose words plus a page of code.

## coherence19 [major] r09-libraries.html
- location: "For PPO, two sets of numbers live in your head." … the calc block "Field Guide §3.4.5 and §3.6.1 / SB3 default"
- problem: Redundancy: the SB3-vs-Field-Guide PPO defaults are the same three differences in r03's knob table (both columns), r03's lead paragraph and takeaway, r02's knob row, r08's second table and r10's PPO cell. r09 also repeats SB3's PPO values in its own defaults table one paragraph later.
- fix: Replace the three sentences and the calc block with: "For PPO, Card 3’s knob table sets SB3’s defaults, which your <code>train_rover.py</code> and Lab 1 ran, beside the Field Guide’s worked settings: 10 against 4 epochs, minibatch 64 against 512, entropy 0.0 against 0.01." Saves about 75 words.

## coherence20 [major] r08-side-by-side.html
- location: items 1, 5 and 6: "Fresh data or stored data." / "Where exploration comes from." / "What it asks of the policy."
- problem: Redundancy: these items restate, row by row, the table just above them ('Learns from', 'Reuses old data', 'Exploration', 'Needs from the policy', 'Survives a diffusion or flow policy?') and r00's threads 2 and 4. Item 6 also repeats the table's takeaway. Items 2, 3 and 4 add contrasts found nowhere else.
- fix: Delete items 1, 5 and 6. Replace the takeaway with: "Beyond the table, three things separate the methods: a V or a Q judge, what limits one update, and whether it can choose an action nobody logged." Saves about 120 words.

## coherence21 [major] r08-side-by-side.html
- location: "Going online neither crashed AWAC nor measurably improved it. And on a cheap simulator"
- problem: Redundancy: this paragraph repeats r04's rover box word for word. The three paragraphs after the matched-steps table restate r06's rover box (the 50k gap, 30–50× compute) and r07.
- fix: Delete the 'Going online…' paragraph. Merge the three post-table paragraphs into: "At 50k, three seeds give p ≈ 0.16: SAC led, by an uncertain amount. PPO went on to 65.3&nbsp;% at 1M; SAC was not run past 300k, and its 300k row is a 50-episode check, not the 53.7&nbsp;% final. None of this makes SAC more sample-efficient in general, or cheaper: each step cost 30–50× PPO’s compute, and on a real robot 50k steps are 2.8&nbsp;h of driving." Every MUST-NOT stays covered. Saves about 80 words.

## coherence22 [major] r09-libraries.html
- location: Figure 9.1 caption "Card 7’s way, logs in every online batch, has no general library"; short-answer table "Card 7’s way instead, prior data in every online batch"; h3 "The JAX references: RLPD and HIL-SERL"
- problem: Redundancy: r09 says 'RLPD has no general library; start from Lab 5 / LeRobot' four times: caption, table row, matrix paragraph and the JAX section. r07's train box and r10's RLPD cell say it again.
- fix: Delete the caption sentence and the table-row sentence. Delete the JAX h3 section. Append to the matrix paragraph that starts "RLPD is not a class anywhere either": "The official RLPD and HIL-SERL code is JAX on older pinned stacks (RLPD unchanged since 2023, HIL-SERL built for a Franka): read it next to Field Guide §7.3 and §7.4.3, but don’t port your rig to it." Saves about 85 words.

## coherence23 [major] r09-libraries.html
- location: pitfall box "Library traps the Field Guide already warned you about": "SB3’s TD3 does not explore unless you pass action_noise"
- problem: Redundancy: every item is already on its home card and, except the resume item, in r09's own defaults table just above the box: TD3 action noise (r05 four times, r09 table), ent_coef's two jobs (r06 pitfall), utd_ratio per learner call (r07 train box, r09 table), the resume config (r07 pitfall and rig section, r09 recall Q3). Only the timeout sentence (SB3 vs CleanRL) is new.
- fix: Delete the first paragraph and the sentence starting "A resumed LeRobot run keeps its checkpoint’s config". Keep only "A timeout is not an ending: SB3’s replay buffer keeps bootstrapping through time limits for you, and CleanRL stores only terminations as dones (§5.2.5)." Alternatively, move that sentence into the defaults table's 'other' row and drop the box. Saves about 85 words.

## coherence24 [minor] r09-libraries.html
- location: "The docs give three tuning tips. Start temperature_init at 1e-2"
- problem: Redundancy: the values (1e-2, 2 s vs 4 s) are in the LeRobot column of the defaults table on the same card, and in r06's knob table.
- fix: Replace the paragraph with: "The docs advise <code>temperature_init</code> 1e-2 (one “too high can make human interventions ineffective”), weight pushes every 1–2 s instead of 4 s, and <code>policy.storage_device</code> \"cuda\" if GPU memory allows; your lift config already does the first two." Saves about 20 words.

## coherence25 [minor] r09-libraries.html
- location: library notes: "It ships A2C, DDPG, DQN, PPO, SAC and TD3." / "It has BC, AWAC, IQL, CQL, TD3+BC and Cal-QL" / "It has losses for REINFORCE, A2C, PPO, DDPG, TD3, SAC"
- problem: Redundancy: these 'what it ships' lists repeat the algorithm × library matrix one section up. The same goes for CleanRL's 'for continuous actions there are PPO, SAC, TD3 and DDPG files' and 'It has no A2C, TRPO or offline files', which the code comment repeats a third time.
- fix: Cut each list down to what the matrix lacks: SB3 "(it also has DQN)", d3rlpy "(also CQL and TD3+BC)", TorchRL "(also CQL and TD3+BC; none for AWAC)". Delete CleanRL's two sentences. Saves about 60 words.

## coherence26 [minor] r09-libraries.html
- location: d3rlpy note: "Its logged actor_loss is a sum over the batch: expect tens of thousands"; short-answer table: "Its own venv: it pins an old gymnasium."
- problem: Redundancy: r04's train box already says the actor loss is a sum (about 4 × 10⁴, read the trend). The own-venv warning appears five times (r04, r09 table, Figure 9.1, the d3rlpy note and its code comment, r10).
- fix: Delete the actor_loss sentence from the d3rlpy note, and delete "Its own venv: it pins an old gymnasium." from the table row; the d3rlpy note keeps the warning. Saves about 40 words.

## coherence27 [minor] r09-libraries.html
- location: "That makes them your best reference for the two methods no library ships cleanly, AWR and RLPD."
- problem: Redundancy: within r09 this is the fourth statement that AWR and RLPD have no library home (matrix paragraph, matrix takeaway, recall Q2), and the section's own takeaway repeats it again.
- fix: Delete the sentence. Saves about 20 words.

## coherence28 [minor] r03-ppo-gae.html
- location: knobs lead: "Your train_rover.py and Lab 1 ran SB3’s defaults: 10 epochs, minibatch 64"
- problem: Redundancy: the table directly below has the columns 'your runs (SB3 defaults, 8 envs)' and 'Field Guide §3.4.5 / §3.6.1', and the takeaway says it a third time. The contract's 'say it plainly' is met by the table and the takeaway.
- fix: Delete the two-sentence lead paragraph. Saves about 40 words.

## coherence29 [minor] r03-ppo-gae.html
- location: train box: "Its task configs differ from SB3’s: 24–32 steps per env, 5 epochs"
- problem: Redundancy: r09's defaults section gives the same rsl_rl config (24 steps per env, 5 epochs, KL-adaptive learning rate) in more detail.
- fix: Delete the sentence. The box ends "…use rsl_rl’s PPO (Isaac Lab’s docs say to start there). More in Card 9." Saves about 15 words.

## coherence30 [minor] r00-map.html
- location: "Where to start: with five minutes, read this page and the cheat sheet at the end of Card 10."
- problem: Redundancy: this repeats the frontmatter's last paragraph almost word for word, two pages earlier.
- fix: Delete both 'Where to start' sentences. The paragraph becomes: "Figure 0.1 draws the family tree, and the four threads below cut across its branches." Saves about 28 words.

## coherence31 [minor] frontmatter.html
- location: "The gripper hangs 3&nbsp;cm above a cube, slightly to the left, and the log holds three choices."
- problem: Redundancy: the full three-grasps set-up is told in the frontmatter, again with numbers in r02 ('the gripper hangs 3 cm above a cube, slightly left…') and listed in r00's calc block. r02 is where the toy is first used, so its set-up is the one to keep.
- fix: Replace the paragraph's middle with: "The one that runs through the cards is Chapter 4’s <em>three grasps</em> (Card 2 sets it up): every method on the “push good actions up” line changes the same three probabilities, so the methods differ by numbers on one familiar example." Keep the first and last sentences. Saves about 55 words.

## coherence32 [minor] r10-bridge-cheatsheet.html
- location: item 2: "A good action’s push stops once that ratio passes 1.2 and a bad one’s"
- problem: Redundancy: the same card's gate answer ('why does PPO clip the ratio?') states the one-sided rule again, as do r00, r03 (three times) and r08.
- fix: Delete this sentence from item 2 and keep the three-grasps sentence ("On the three grasps, a3’s push stopped once its probability reached 0.40…"). The rule stays in the gate answer. Saves about 35 words.

## coherence33 [minor] r05-offpolicy-td3.html
- location: pitfall: "No exploration. SB3’s TD3 adds no exploration noise unless you pass action_noise."
- problem: Redundancy: on this one card the warning also appears in the knob table (SB3: None), the code comment, the takeaway ('Pass action_noise') and recall Q3.
- fix: Delete this pitfall item; keep the code comment, the takeaway and the recall check. Saves about 15 words.

## coherence34 [minor] r08-side-by-side.html
- location: intro "Cards 2 to 7 took the methods one at a time."; Figure 8.1 caption "Conditioning (RECAP) feeds the advantage in as a “good” or “bad” tag."
- problem: Redundancy: the intro restates the h2s. The caption's 'policy class comes first because it overrides the rest' repeats the prose above it, and the RECAP gloss repeats r00 thread 4 and r10.
- fix: Delete the intro paragraph. Trim the caption to: "Which method when? Ask from the top and take the first “yes” (Gentle Figure 12.7 asks in the same spirit). The library for each answer is in Card 9." Saves about 45 words.

## coherence35 [minor] r07-rlpd.html
- location: "Half of every batch is prior data, and the target trusts the lower of two random critics."
- problem: Redundancy: the equation's underbraces say exactly this. 'Half of every batch' already appears in the breath line, an h2 title, the idea takeaway and the equation takeaway.
- fix: Delete the sentence. The paragraph starts "The actor’s loss is Card 6’s, but on the mean of all ten critics." Saves about 15 words.

# facts

I checked 267 claim rows (about 340 individual numbers, defaults and pointers) and found no critical or major problems, only three minor ones. There are no wrong numbers or contradictions, no MUST-NOT violations and no broken pointers. The full table is at /tmp/claude-1000/s/282169807891/scratchpad/refresher/audit/facts-table.md.

Checks:
- Toy numbers in the text and figures: matched toy_numbers_output.txt and fig07_numbers.py, or were recomputed by hand.
- Rover results: matched rover-facts.md and FACTS §2–9.
- Library defaults: SB3 2.9.0 (read from the installed code), vendored LeRobot @4cec234f, and the lift config.
- Lab flags and imports: read from the source files.
- Pointers: every Field Guide § and Gentle § named in the cards exists and covers the topic cited. The gate answers match ROADMAP Phase 0/1.
- Code: all 8 snippets match the cards apart from trivial omissions.

One earlier doubt is resolved: the 2 mm TD3 noise figure is in FG §6.1.2.

The three minor findings:
1. Card 7: the 99.1% intervention figure comes from FG §4.1.2 (cube run), not the cited §16.5.3, and the run is not named.
2. Card 10: the 128-to-8.5 demo share has no time anchor (8.5 holds only at the end of the lift run).
3. Card 3: the approx-KL of about 0.006 is correct but is sourced from FACTS §4 rather than rover-facts.md.

## facts0 [minor] /mnt/Storage/projects/rl/textbook/refresher/r07-rlpd.html
- location: "One early session was 99.1% interventions, a normal start (Field Guide §16.5.3)."
- problem: The pointer is imprecise and the run is not named. The exact 99.1% comes from FG §4.1.2 ("in one early session of your first working run, 99.1% of frames were interventions"), which is the cube task, not the lift run. FG §16.5.3 only says "99%". The sentence sits between rig-table rows and the lift-run eviction story, so a reader may take it as a lift-run number.
- fix: Replace with: "One early session of your first working run (the cube task) was 99.1% interventions, a normal start (Field Guide §4.1.2, §16.5.3)."

## facts1 [minor] /mnt/Storage/projects/rl/textbook/refresher/r10-bridge-cheatsheet.html
- location: "where one buffer would shrink your demos from 128 to 8.5 of 256"
- problem: The numbers are right (fig07_numbers.py: 128 at 1,913 online frames, 8.5 at 55,824), but they have no time anchor. 8.5 holds only at the end of the whole lift run (FG §7.1.2). Card 7's figure gives the anchors; this gate answer drops them, so it reads like the value at any time.
- fix: Replace with: "where one shared buffer would shrink your demos from 128 of 256 (at 1,913 online frames) to 8.5 by the end of your lift run"

## facts2 [minor] /mnt/Storage/projects/rl/textbook/refresher/r03-ppo-gae.html
- location: "your SB3-default baselines ran at a median approximate KL of about 0.006"
- problem: The number is correct (FACTS §4: medians 0.0062 / 0.0059 / 0.0061). But it is not in notes/rover-facts.md, and REFRESHER.md says rover numbers come only from that file. This breaks the sourcing rule, not the facts.
- fix: Leave the card as it is. Add this line to /mnt/Storage/projects/rl/textbook/refresher/notes/rover-facts.md: "Baseline PPO (SB3 defaults) median approx_kl per seed: 0.0062 / 0.0059 / 0.0061, so about 0.006 (FACTS §4)."

# cold

Verdict: it works as a reminder, but it runs long. Each card opens with the problem, and the three-grasps thread makes the differences concrete: PPO stops a3 at 0.40, AWR gives it 84.4%, TD3 100%, and SAC matches AWR only because the data policy is uniform. Card 8 and the gate table bring it together. The libraries card fits his situations. All TOC page numbers are right, every Gentle and Field Guide pointer resolves, and I found no MUST-NOT breach. But the book is 52 pages with 17.6k prose words, against about 30 pages and 11-13k. Rover boxes (Cards 5-7) and calc blocks that restate their own figures still read like a results digest.

Top 5 changes:
1. Fix Figure 7.2, which is split across pp. 34-35.
2. Fix the cheat sheet's TD3 row ('climbs the lower of two critics'; the book says critic 1 only) and add a 'Flow policy?' column.
3. Delete the duplicates: Card 9's three SB3 snippets and PPO-defaults block, Card 8's repeated AWAC paragraphs, and the calc blocks in Cards 3, 4 and 6.
4. Cut the rover boxes in Cards 5-7 to a headline plus one lesson, so Cards 3, 4, 5 and 7 each fit four pages (about 44 pages total).
5. Explain 182,658 vs 282,658, trim Card 5's symbol line, and add a cheat-sheet TOC entry and a PDF outline.

Page renders: /tmp/claude-1000/s/282169807891/scratchpad/refresher/audit/

## cold0 [critical] textbook/refresher/r07-rlpd.html (render: textbook/build/build_refresher.py CSS)
- location: Figure 7.2, right panel title "A min over more critics sits further below the truth" (PDF pp. 34-35)
- problem: Chrome slices the single Figure 7.2 SVG at the page break despite `figure { break-inside: avoid; }`. Page 34 shows the left panel and the right panel's empty axes (0, -0.5, -1.0, -1.5, no bars). Page 35 opens with the bars, -0.56 / -1.54 labels and the M axis, with no frame. Neither half can be read. pdftotext on p35 confirms the split. No other figure splits.
- fix: In build_refresher.py's CSS add `figure svg { display: block; margin: 0 auto; break-inside: avoid; page-break-inside: avoid; }` and re-render. If p34/35 still splits, add a class to this one figure (e.g. `<figure class="page-top">` with `.page-top { break-before: page; }`), since inline styles are not allowed. The cuts proposed for Card 7 below may also reflow it. Check pp. 34-35 after re-rendering.

## cold1 [critical] textbook/refresher/r10-bridge-cheatsheet.html
- location: Cheat sheet, TD3 row, One-line idea: "an actor climbs the lower of two critics" (p. 52)
- problem: This is wrong and contradicts Card 5 ("It climbs critic 1 only", p. 26) and Field Guide Ch5 ("the actor climbs only the first critic"). The min of two is used only in the target. The cheat sheet is the page meant to stand alone, so the error would stick.
- fix: Replace the cell with: "an actor climbs the critic; the target believes the lower of two".

## cold2 [major] textbook/refresher/r10-bridge-cheatsheet.html
- location: Cheat-sheet header "Method · One-line idea · The equation · Data · Main knob (typical) · Train with"
- problem: Used on its own, the cheat sheet drops thread 4 (what each method needs from the policy). That is the one difference that matters this week, as he starts Part III. Card 8's last column has it, but the one-page sheet does not, and its one-line takeaway covers only data sources.
- fix: Add a narrow 7th column, "Flow policy?": REINFORCE "no: log π" · A2C "no" · PPO "no: the ratio" · BC "yes" · AWR "yes" · AWAC "partly" · TD3 "weakened" · SAC "no: log π at its samples" · RLPD "no, as SAC". Change the In-one-line to: "Nine methods, one problem: the first three learn from fresh tries, the next three from a log, the last three from everything they stored; only the supervised-loss ones walk into Part III."

## cold3 [major] textbook/refresher/REFRESHER.md (whole book)
- location: "Target length: about 11–13k prose words, about 30 pages."
- problem: The checker counts 17,632 prose words, and the PDF is 52 pages. That is roughly 1.5-1.7× the target for a 'just so I remember' read. Four algorithm cards run to 5 pages, and each ends on a 40-60% empty page: p18 (Card 3), p23 (Card 4), p28 (Card 5), p37 (Card 7). Card 9 is 8 pages (42-49). As the reader I would skip Card 8's rover section (pp. 40-41), Card 9 after p. 44, and most rover tables.
- fix: Apply the cut findings below: duplicate snippets and PPO-defaults block in Card 9; repeated AWAC paragraphs in Card 8; calc blocks that restate figures in Cards 3, 4 and 6; rover boxes in Cards 5-7; LeHome table in Card 1. Target: Cards 3, 4, 5 and 7 at 4 pages each, Card 9 at about 5, and roughly 43-44 pages in total, with no memory trigger lost.

## cold4 [major] textbook/refresher/r09-libraries.html
- location: h2 "Three snippets that ran" + "These ran on CPU, with SB3 2.9.0 from your rover venv." (pp. 47-48)
- problem: The three 'Train it: PPO/SAC/TD3 in SB3' boxes repeat, nearly verbatim, the Train it boxes of Cards 3, 6 and 5. That is about 0.8 page of the book's longest card, with nothing new.
- fix: Replace the three boxes with: "The three SB3 snippets are the Train it boxes of Cards 3 (PPO), 6 (SAC) and 5 (TD3). Each ran on CPU for 2,000 Pendulum steps, which proves the call path only. RL Zoo's tuned budgets are 20,000 steps for SAC and TD3, and 100,000 for PPO with 4 envs." Keep the "Three more ran the same day" list.

## cold5 [major] textbook/refresher/r09-libraries.html
- location: "For PPO, two sets of numbers live in your head." + calc "epochs per rollout  4   n_epochs 10" (p. 46)
- problem: This is the third time the book compares the Field Guide's PPO settings with SB3's: Card 3's knob table and one-line (p. 17), this calc block, and the SB3 PPO column of the defaults table on the next page. Each repeat costs space and reads like a textbook.
- fix: Delete the calc block and the two sentences before it. Replace them with: "Card 3's knob table puts the Field Guide's PPO (4 epochs, minibatch 512, entropy 0.01) beside SB3's defaults, which your rover ran. Neither is wrong; know which one a result came from." Then continue with "PPO in Isaac Lab differs again…".

## cold6 [major] textbook/refresher/r08-side-by-side.html (and r06-sac.html)
- location: "What the labs do say is local, and it comes from an ablation" / "Going online neither crashed AWAC nor measurably improved it." (p. 41)
- problem: Two paragraphs repeat Card 4 (the MC-advantage ablation 34.0% vs 54.0%, and 'Going online neither crashed…', word for word). The matched-steps SAC/PPO table repeats the 'SAC vs PPO at 50k' and 'later' rows of Card 6's rover box (p. 32). He meets the same numbers three times.
- fix: In r08, replace both paragraphs with one: "The one causal result is Card 4's ablation: given Monte-Carlo advantages, AWAC fell to AWR's level, so on this dataset the judge made the difference." Keep the matched-steps table here, its single home. In r06's rover calc, delete the two rows starting "SAC vs PPO at 50k" and "later". Replace them with the sentence "SAC against PPO at matched steps: Card 8."

## cold7 [major] textbook/refresher/r04-awr-awac.html
- location: "The offline result cost 282,658 env steps: on a cheap simulator" (p. 22)
- problem: A few lines above, the rover table header says "182,658 steps from your 100k-step PPO checkpoint". The two numbers differ by one digit and the difference is not explained, so it reads like a typo. The reader stalls on it. Card 8 (p. 41) has the same 282,658 with no breakdown.
- fix: Rewrite: "The offline result cost 282,658 env steps (100k to train the collector, plus the 182,658 it logged): on a cheap simulator, PPO from scratch is the better deal in total steps."

## cold8 [major] textbook/refresher/r04-awr-awac.html
- location: calc block "β = 1:  weight exp(Â/1)     0.368 … 7.389" (p. 20)
- problem: Figure 4.1, directly above, already prints the weights (0.37/1.00/7.39, 0.82/1.00/1.49) and the shares (4.2/11.4/84.4, 24.7/30.2/45.1). The 9-line calc repeats them, and the In-one-line repeats them a third time. This padding is part of why Card 4 spills onto a half-empty 5th page.
- fix: Replace the calc block with a one-line calc: "best over worst: 7.389 / 0.368 = 20 : 1 at β = 1;  1.492 / 0.819 = 1.8 : 1 at β = 5".

## cold9 [major] textbook/refresher/r03-ppo-gae.html
- location: calc "old policy 1/3 each, ε = 0.2: a3's push stops once a3 reaches 0.40" (p. 15)
- problem: Figure 3.1 sits right under this calc and labels the same points (a3 at 0.38: +2.28; at 0.45: +2.40 flat; a1 at 0.30: -0.90; at 0.20: -0.80 flat). The block repeats them and makes Card 3 run to a half-empty 5th page (p. 18).
- fix: Delete the calc block. Change the sentence before it to end: "…that is why it is called pessimistic. Figure 3.1 shows it on the three grasps: a3's push stops once it reaches 0.40, a ratio of 1.2."

## cold10 [major] textbook/refresher/r06-sac.html
- location: calc "α = 1: weights exp(Q/α)  0.368 / 1.000 / 7.389" (p. 30)
- problem: Figure 6.2, immediately below, shows the same shares (4.2/11.4/84.4) and soft values (2.170 / 2.000 / 1.432). It is the fourth time 4.2/11.4/84.4 appears in calc form (cover, Card 0, Card 4, here). The thread is good, but repeating it in calc form is padding.
- fix: Delete the calc block. End the sentence before it with: "…it gives Figure 6.2: the same 4.2 / 11.4 / 84.4 % as AWR, and a soft value of 2.170 against greedy's 2.000."

## cold11 [major] textbook/refresher/r07-rlpd.html
- location: "Part of the head start is the warm-up: runs without the file" (rover box, p. 36)
- problem: The densest box in the book: a 9-row calc with intervals and per-seed values, then two paragraphs of seven caveated sentences. It reads as a results digest, not a reminder. The 'AWAC, Lab 3' row and the 'honest surprise' sentence repeat Card 8's ladder. This box is why Card 7 spills onto a 60%-empty p. 37.
- fix: Keep the calc rows setup / finals (UTD 10, UTD 1) / head start 2.5k / your rig's critic, ensemble, UTD. Drop the rows '5k', 'uniform' and 'AWAC, Lab 3'. Replace both paragraphs with: "The file bought a head start, part of it the earlier warm-up (1,000 steps, not 5,000), not a better final policy. UTD 10 cost 5.6× the compute of UTD 1 for a small early gain. LayerNorm off did not diverge here, on one env." This keeps every MUST-NOT caveat.

## cold12 [major] textbook/refresher/r05-offpolicy-td3.html
- location: symbols line "\(a_\theta(s, z)\) a Gaussian actor’s sample, mean plus spread times \(z\)"
- problem: Card 5's symbol line introduces about 10 new symbols, and the card has 19 inline TeX, the most in the book. Your notes say symbol saturation is what made Ch5-6 too dense. a_θ(s,z) is used once here (the Figure 5.2 paragraph) and is properly Card 6's symbol.
- fix: Delete "· \(a_\theta(s, z)\) a Gaussian actor’s sample, mean plus spread times \(z\)" from the symbol line. On line 68 change "The pathwise estimate writes the sample as \(a_\theta(s, z)\) and reads the critic’s slope there" to "The pathwise estimate writes the sample as mean plus spread times fixed noise and reads the critic’s slope there". Keep z, since the TD3 target uses it.

## cold13 [minor] textbook/refresher/r05-offpolicy-td3.html
- location: rover calc "Lab 4 SAC probe, 3 seeds each     one critic (to 100k)" (p. 27)
- problem: A TD3 card's rover box about SAC. Its 4-line table has a floating "mean difference 66.9" between columns and 'not run' cells, which is hard to decode at a glance.
- fix: Replace the calc and paragraph with prose: "You did not run TD3, but Lab 4's SAC tested its first fix. From 40k steps on, one critic overestimated by at least +52.9 at every check; two critics stayed at or below +9.5. Later, two critics leaned the other way (mean −19.3), as the coin flip's minimum predicts, though the lab did not isolate the cause."

## cold14 [minor] textbook/refresher/r04-awr-awac.html
- location: "One PPO run of a million steps on your rig would cost about 48.6 hours" (p. 19)
- problem: Three different control rates appear for the same arm: Card 1 says "Thirty times a second" (and Fig 1.1 '30 per second on the SO-101'), Card 4's 48.6 h assumes the book's nominal 10 Hz plus 15 s resets, and Card 7 says "your rig's 5–7 steps per second". He runs that rig and will notice. The book is the source of each figure, but the refresher states the 48.6 h without its assumption.
- fix: "One PPO run of a million steps on your rig would cost about 48.6 hours of arm time (the book's arithmetic: a nominal 10 steps per second, plus a 15 s reset per episode)."

## cold15 [minor] textbook/refresher/frontmatter.html
- location: "Each method gets one card of three or four pages." (p. 2)
- problem: This is wrong for the assembled PDF. Cards 1-7 run 4, 4, 5, 5, 5, 4 and 5 pages.
- fix: "Each method gets one card of four or five pages." (or "of about four pages" after the cuts).

## cold16 [minor] textbook/refresher/frontmatter.html + textbook/build/render.js
- location: "read Card 0, the map, and the cheat sheet at the end of Card 10"
- problem: The five-minute path depends on finding p. 52, but the TOC lists only Card 10 at p. 50, the front matter gives no page number, and the PDF has no outline or bookmarks (pypdf: outline None), so on the iPad he has to scroll. The TOC links do work, and all 11 TOC page numbers are correct.
- fix: Add a TOC entry after Card 10: `<li><a href="#r10-cheat"><span class="toc-num"></span> The one-page cheat sheet</a></li>` (p. 52). Front matter: "…and the cheat sheet at the end of Card 10 (page 52)". In render.js:52 add `generateDocumentOutline: true` to the printToPDF options. The PDF is already tagged; check the effect on the main book build too.

## cold17 [minor] textbook/refresher/r00-map.html
- location: "Where to start: with five minutes, read this page and the cheat sheet"
- problem: This repeats the front matter's "If you have five minutes…" paragraph two pages earlier, almost word for word.
- fix: Delete the two "Where to start" sentences, ending the paragraph at "…every later card says where it sits on each."

## cold18 [minor] textbook/refresher/r02-policy-gradients.html
- location: calc "shared push (both up):           size ≈ 41.4    averages to zero" (p. 12)
- problem: 'size ≈ 41.4' and 'size = 0.60' are vector lengths from the book's 2-D example, but nothing here says what is being measured. The reader stalls decoding them; the memory trigger is the 69× and the 167 days.
- fix: Replace the first three calc lines with: "two episodes, returns 100 and 101, no baseline" / "the shared push is 69 × the useful difference, and averages to zero" / "noise ÷ signal = 69  →  about 69² = 4,800× more episodes for the same accuracy". Keep the last two lines.

## cold19 [minor] textbook/refresher/r08-side-by-side.html
- location: "BC (Lab 2)</td><td>24.0 % [20, 29]</td><td>23 / 24 / 25</td><td>the log only"
- problem: BC and AWR trained on the same log, but the AWR row says "the log only: 282,658 env steps" and the BC row only "the log only". The ladder looks like BC was cheaper.
- fix: Make the BC cell "the log only: 282,658 env steps".

## cold20 [minor] textbook/refresher/r10-bridge-cheatsheet.html
- location: "Part III replays the ratio on the mug, then shows why"
- problem: He has not opened Part III yet, so 'the mug' is an unexplained reference.
- fix: "Part III replays the ratio on its running toy, an arm and a mug, then shows why a flow policy cannot supply it…"

## cold21 [minor] textbook/refresher/r10-bridge-cheatsheet.html
- location: "That dial is β in π*0.6 and α in LeHome"
- problem: With the subscript, π*₀.₆ reads as maths (π* times 0.6), not as a model name, so the reader stalls.
- fix: "That dial is β in the π*0.6 paper and α in LeHome's, so read each letter by its paper."

## cold22 [minor] textbook/refresher/r06-sac.html
- location: "SAC’s contains none, so it works the other way round."
- problem: "The other way round" is vague; the reader has to guess what is reversed until the next paragraph.
- fix: "…SAC's contains none, so instead of weighting logged actions, its actor proposes actions and the critics score them."

## cold23 [minor] textbook/refresher/r07-rlpd.html
- location: "\(\mathcal{M}\) the random subset of size \(M\) (2) drawn from them"
- problem: Calligraphic M and plain M are defined in one breath ('the subset of size M'), a symbol-decoding stall.
- fix: "\(\mathcal{M}\) the random pair of critics drawn for each target (its size, \(M\), is 2)"

## cold24 [minor] textbook/refresher/r07-rlpd.html
- location: "20 (paper), 10 (Lab 5), about 2 (your rig)" (knob table, p. 35)
- problem: Train it (p. 37) warns that LeRobot's utd_ratio counts per learner call, not per transition, and his config's utd_ratio is also 2. The reader cannot tell whether 'about 2' is the config value misread or the measured rate.
- fix: "20 (paper), 10 (Lab 5), about 2 per transition on your rig (measured, Field Guide §7.4.2)"

## cold25 [minor] textbook/refresher/r01-rl-problem.html
- location: "Field Guide §1.4 names five features of real robots that break methods" (p. 8)
- problem: Cut candidate: a 5-row table with LeHome arithmetic (30 × 12 = 360, 600 × 12 = 7,200, 100k/h) recalls Field Guide context, not a method. A reader refreshing PPO and SAC would skip it.
- fix: Replace the table with one sentence: "Field Guide §1.4's five: continuous high-dimensional actions, partial observability, sparse late rewards, costly samples and resets, and the sim-to-real gap." Keep the next paragraph ("The second row is the one you live with…" → "The second one is the one you live with…").

## cold26 [minor] textbook/refresher/r09-libraries.html
- location: "Switch library only when the situation changes: a human on a real arm"
- problem: Figure 8.1's first answer ("Is the policy a diffusion or flow model? → Weighting or RECAP") has no matching library line in Card 9. The question he is about to face is left without a pointer.
- fix: Add after Figure 9.1's caption: "A diffusion or flow policy, Figure 8.1's first answer, is Part III's business: no library on this card trains one with RL."

## cold27 [minor] textbook/refresher/r09-libraries.html
- location: "<th>Your situation</th><th>Pick</th><th>Why, and the one thing to watch</th>" (pp. 42-43)
- problem: The situation table splits after four rows. Paged.js does not repeat the thead, so the last two rows (CPU envs, JAX speed) sit headless on p. 43.
- fix: Add class `keep` (`<table class="tbl compare keep">`), or move the two last rows above the Isaac Lab row so the split falls between related groups.

## cold28 [minor] textbook/refresher/r03-ppo-gae.html, r08-side-by-side.html, r09-libraries.html
- location: h2 "Knobs and failure modes" (p. 16); "Your rover’s numbers, and how far to trust them" (p. 40); "Three snippets that ran" (p. 47)
- problem: Each heading sits at a page foot with 1-2 lines, and its table or boxes start on the next page, leaving 20-25% blank. These are near-orphan headings.
- fix: After the cuts, re-render and check. If they persist, add `h2 { break-after: avoid; } h2 + p { break-after: avoid; }` to build_refresher.py's CSS.

## cold29 [minor] textbook/refresher/r07-rlpd.html
- location: Figure 7.2 left: "LayerNorm: stays near −0.2" and "−110.6" on axis "size of the critic output |Q|"
- problem: The y-axis is a magnitude on a log scale, but the labels carry minus signs, which is a small decoding snag.
- fix: Label "110.6" and "LayerNorm: stays near 0.2", or rename the axis "critic output, size (log scale)" and keep the signs in the caption.

## cold30 [minor] textbook/refresher/r10-bridge-cheatsheet.html
- location: "Phase 1 (c): why does SAC need log π" / "Phase 1 (c): what do symmetric sampling"
- problem: Two rows carry the same label, which looks like a typo, although ROADMAP's gate (c) does have two parts.
- fix: "Phase 1 (c), first part: …" and "Phase 1 (c), second part: …"

