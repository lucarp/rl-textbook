# REFRESHER.md: the contract for *PPO, SAC and Friends, Remembered*

A gentle refresher of Field Guide Chapters 1–7 (Parts I–II). It is built with
`build/build_refresher.py` into `textbook/rl-field-guide-part1-2-refresher.pdf`.

## 0. The reader and the job

- **The reader has already read the full chapters.** He found them "too much math, too dense", but he did the work.
- **He is about to start Part III**, using the gentle edition (`textbook/rl-field-guide-part3-gentle.pdf`).
- **He asked for "a gentle reminder overview of PPO, SAC, etc. that I already studied, just so I remember. (Intuition, differences, libraries to use to train them...)".**
- **This is a refresher, not a second textbook.** Its job is to bring back the understanding he built:
  - the intuition behind each method;
  - the one equation that carries it;
  - how the methods differ;
  - what he saw on his own rover;
  - what to train each one with today.
- **It never re-derives.** It points to the Field Guide section for that.
- **Target length:** about 11–13k prose words, about 30 pages. Density is the enemy, not length. *(Revised after the whole-book audit, 2026-12-15: the first full draft ran to 17.6k words and 52 pages. The rulings cut redundancy and padding only, to about 44 pages, and kept every memory trigger. See `plans/AUDIT-RULINGS.md` G3.)*
- **His background:** he trained PPO with SB3 on his own rover env. He built AWR, AWAC, SAC and RLPD himself in the rover lab guide (Labs 1–5). He runs HIL-SERL (LeRobot) on a real SO-101 arm.

## 1. Ten rules

1. **Problem first, then the fix.** Every card opens with what was wrong before this method.
2. **Words, then picture, then numbers, then the equation.** The equation comes last and is labelled with `\underbrace{...}_{\text{...}}`.
   - `\color` is not available offline.
   - No `<` or `>` inside TeX; write `\lt` and `\gt`.
   - ASCII only inside TeX.
3. **At most 2 key equations per card**, in `<div class="key-eq">`, plus at most 4 display equations.
   - Inline TeX: cap 40 per card, target ≤ 25.
   - Name things in words. Spend symbols only where the reader will meet them again (papers, code, Part III).
4. **Each card follows one arc:** problem → idea → the one equation → knobs and failure modes.
   - Then come the rover box, the train box, the recall box and the Field Guide line.
   - Every `<h2>` section ends with a `<p class="takeaway">` (rendered "In one line →").
5. **Toys are the book's own, so they trigger memory.** Every number on them is in `plans/toy_numbers_output.txt`, recomputed from the book; use nothing else.
   - **The thread toy is "the three grasps" (Field Guide §4.4.2, reused in §6.4).** The gripper is 3 cm above a cube, slightly left, with 100 logged frames per action:
     - a1, close now (misses): Â = −1;
     - a2, descend 1 cm: Â = 0;
     - a3, shift right, then descend: Â = +2.
   - **The thread "push good actions up" is shown on this toy, on every card it touches:**
     - PG (Card 2): pushes ∝ Â.
     - PPO (Card 3): the clip stops the push when a3 reaches 0.40, a ratio of 1.2. Example: a3 rises to 0.45, ratio 1.35, objective 2.40, flat.
     - AWR (Card 4): 4.2 / 11.4 / 84.4% at β = 1, 24.7 / 30.2 / 45.1% at β = 5.
     - TD3 (Card 5): the argmax gives 100% a3.
     - SAC (Card 6): exp(Q/α) at α = 1 gives the same 4.2 / 11.4 / 84.4%, *only because the data's policy here is uniform*. The soft value is 2.170, against greedy 2.000 and uniform 1.432.
   - **Each card also recalls its chapter's own toy:**
     - Card 1: the 4-step gridworld (G at γ = 0.9: 6.48, 7.2, 8.0, 10).
     - Card 2: the loaded die ($1/$2/$9; one round takes the mean from $4.00 to $4.53) and the 100/101 variance example (69×, 167 days).
     - Card 3: the rover ratio toy (0.162) and the GAE toy (Â₀ = 0.04 / 0.285 / 0.31 at λ = 0 / 0.95 / 1).
     - Card 5: the grasp-approach Bellman toy (0.976 / 0.878 / 0.790) and the coin flip (5.50 / 5.00 / 4.75).
     - Card 6: the coin entropies, the corridor and the room, the 0.80 vs 0.82 flip-flop (Boltzmann 40 / 60).
     - Card 7: the demo share per batch (128 → 41 → 8.5 of 256 frames).
   - Recall each one briefly (2–4 sentences or one calc block), never re-derive it.
6. **Rover numbers come only from `notes/rover-facts.md`** (itself from rl-rover's FACTS.md).
   - Copy them verbatim, with their caveats.
   - Never claim what FACTS lists under "must NOT claim".
7. **Library facts come only from `notes/libraries.md`**, after its verification log, or from snippets in `notes/snippets/` marked as run.
   - Anything marked uncertain stays out, or is labelled "check before relying on it".
8. **Short sentences, one idea per paragraph, ≤ 4 sentences per paragraph**, at most 6 sentences longer than 30 words per card.
   - No hidden algebra (no ⟹, "it follows that", "one can show").
   - No side-roads: no paper histories or author names in the main line. Papers appear only in the Field Guide line, at most one per card.
9. **Number discipline:** ≤ 3 numbers per prose sentence. More numbers go in a `<pre class="calc">` block or a table.
10. **Voice:** second person and warm, like a colleague who knows he has done the work ("You saw this on your rover: …").
    - No condescension.
    - No "simply" or "obviously".

## 2. Card skeleton (algorithm cards r01–r07)

```html
<section class="chapter" id="r03">
<h1>3 · PPO and GAE</h1>
<p class="breath">The whole idea in one or two sentences.</p>
<p class="symbols">Symbols on this card. New: … Reused: …</p>

<h2>The problem it fixed</h2> … <p class="takeaway">…</p>
<h2>The idea</h2> … (figure) … <p class="takeaway">…</p>
<h2>The one equation</h2> <div class="key-eq">\[ … \underbrace … \]</div>
   reading it aloud (prose or a box plain) + doorway numbers in pre.calc … <p class="takeaway">…</p>
<h2>Knobs and failure modes</h2> table of knobs (name | what it trades | typical value) + box pitfall … <p class="takeaway">…</p>

<div class="box rover"><div class="box-title">What you saw on your rover</div> … </div>
<div class="box train"><div class="box-title">Train it</div> one recommended library, ≤ 8-line snippet or command, "more in Card 9" </div>
<div class="box recall"><div class="box-title">Recall check</div><ol><li>Question? <span class="ans">Answer.</span></li> … 3 items </ol></div>
<p class="fieldguide">Field Guide: §3.2 importance sampling · §3.4 the clip · … · Paper: Schulman et al. 2017.</p>
</section>
```

- Cards with two ideas (3: PPO and GAE; 4: AWR and AWAC; 5: the Q critic and TD3) may split "The idea" and "The one equation" into two h2 pairs. They still stay within 2 key equations and ≤ 6 h2.
- Box classes:
  - required: `rover`, `train`, `recall`, `pitfall`;
  - optional: `plain` ("Reading it aloud"), `jargon` ("Words you will hear"), `deeper` (optional why, dashed; title carries `<span class="opt-tag">&middot; optional, safe to skip</span>`);
  - at most 8 boxes per card.
- Box word caps: recall 170, train 140 (code excluded), rover 130, jargon 150, plain 130, pitfall 120, deeper 150.
- Budgets per algorithm card: 900–1,700 prose words, ≥ 2 SVG figures.
- Other cards' word ranges: r00 300–900, r08 700–1,800, r09 1,400–3,200, r10 500–1,600.
- Checker: `python3 refresher/check_refresher.py [file]`. It must report no violations.

## 3. Mechanics

- Each card is one HTML fragment, `refresher/rNN-*.html`, with one `<section class="chapter" id="rNN">` and one `<h1>`.
- **h2/h3 ids** are prefixed `rNN-`. **SVG ids** (markers, gradients) are prefixed `rNNf`.
- **No inline `style=` on HTML elements.** SVG presentation attributes are fine.
- **SVG figures:**
  - `<figure><svg viewBox="0 0 W H" …>…</svg><figcaption><strong>Figure N.k</strong> — …</figcaption></figure>`, with W ≤ 700 and H ≤ 420.
  - Font: Noto Sans, ≥ 10 px.
  - Every plotted number is computed in Python. Keep the script next to the notes (`plans/figNN_k.py`) if non-trivial.
- **Palette** (the gentle edition's):
  - blue #4878a8 (good, push up, policy);
  - green #4a8a5c (data, logged, offline);
  - orange #b0703a (noise, exploration, randomness);
  - red #b04a4a (bad, push down, failure);
  - grey #888 / #d8dee5 (axes, guides).
- **Tables:** `<table class="tbl">`. Wide comparison tables use `class="tbl compare"`.
- **Code:**
  - `<pre><code>…</code></pre>` inside `box train`, escaped (`&lt;`).
  - Snippets must match a snippet in `notes/snippets/` that ran, or the verified launch command in `notes/libraries.md`.
- **Curly quotes in prose** (`&ldquo; &rdquo; &rsquo;`), or run `gentle/normalize_quotes.py` afterwards.
- **Cross-references:**
  - "Card N" (this refresher);
  - "Field Guide §X.Y" (full edition);
  - "Gentle §N.x" (the Part III gentle edition).
- **Rendering one card:** `cd textbook/build && python3 build_refresher.py --only r03 --out /tmp/claude-1000/s/282169807891/scratchpad/r03.pdf`. Each card uses its own port.

## 4. Cards

| file | h1 | Field Guide | carries |
|---|---|---|---|
| r00-map.html | The whole map on one page | 1.5 + all | the family-tree figure; the four threads |
| r01-rl-problem.html | 1 · The words everything uses | Ch 1 | state, action, reward, return, γ, policy, V, Q, advantage; why robot RL is hard |
| r02-policy-gradients.html | 2 · Policy gradients | Ch 2 | push up log π of good actions; REINFORCE; reward-to-go; baseline; actor-critic; the hidden requirement (log π) |
| r03-ppo-gae.html | 3 · PPO and GAE | Ch 3 | step size; ratio; clip; GAE's λ dial |
| r04-awr-awac.html | 4 · AWR and AWAC | Ch 4 | learning from logged data; BC; exp(A/β) weights; AWAC's Q critic; offline → online |
| r05-offpolicy-td3.html | 5 · Off-policy actor-critic and TD3 | Ch 5 | replay; Bellman target; target nets; actor = learned argmax; pathwise gradient; overestimation; TD3's three fixes |
| r06-sac.html | 6 · SAC | Ch 6 | pay to stay random; soft backup; projection onto exp(Q/α); tanh correction; auto-α |
| r07-rlpd.html | 7 · RLPD | Ch 7 | prior data in every batch; UTD; LayerNorm; ensembles; your rig = RLPD + human |
| r08-side-by-side.html | 8 · Side by side | all | the comparison table; which one when; the differences that matter |
| r09-libraries.html | 9 · What to train them with | all | situation → library; algorithm × library; library cards; defaults; tested snippets |
| r10-bridge-cheatsheet.html | 10 · Into Part III, and the one-page cheat sheet | 2.6, 4.6, 6.x, 7.5 | what Part III needs; roadmap gate questions → cards; one-page table |

## 5. The four threads (every card states its place on each thread it touches)

1. **Push good actions up.**
   - PG pushes log π by A.
   - PPO does the same, but only so far: the ratio clip.
   - AWR re-weights *recorded* actions by exp(A/β), which tilts the data's policy.
   - SAC's policy step projects onto exp(Q/α), which tilts a uniform base. It is AWR's cousin.
   - TD3 follows the gradient of Q to its argmax.
2. **Where the data comes from.**
   - On-policy (PG, PPO): fresh data each update, then thrown away.
   - Offline (BC, AWR, offline AWAC): a fixed dataset.
   - Off-policy online (TD3, SAC): a replay buffer.
   - Hybrid (AWAC fine-tuning, RLPD: half the batch from prior data).
3. **Who judges an action.** The Monte-Carlo return, then a V baseline, then GAE's λ dial between MC and TD, then a Q critic learned from Bellman targets (TD3, SAC), then twin critics, ensembles and LayerNorm (RLPD).
4. **What the method needs from the policy.**
   - log π(a|s) of any given action: PG, PPO, AWR, AWAC.
   - A reparameterized sample, plus log π at its own samples: SAC.
   - A deterministic, differentiable action: TD3.
   - This is the bridge to Part III: a generative (flow or diffusion) policy has no cheap log π, so PG, PPO and SAC break. Weighted regression (AWR) and conditioning (RECAP) survive.

## 6. Sources writers must use (and nothing else for facts)

- `notes/book-ch01-03.md`, `notes/book-ch04-05.md`, `notes/book-ch06-07.md`: the book's intuitions, equations (verbatim notation), knobs, pitfalls and section maps. Open the chapter HTML in `textbook/chapters/` to check anything you quote.
- `notes/rover-facts.md`: every rover number, with its FACTS.md section and its MUST-NOT list. Binding:
  - quote pooled success with its interval or the per-seed values;
  - never rank algorithms by their finals (the budgets differ);
  - write "your rig's critic, ensemble and UTD settings", not "your rig";
  - quote ms/step only as "on one busy core".
- `notes/libraries.md`: library facts after its verification log; `notes/snippets/*.py` hold the snippets that ran.
- `plans/toy_numbers_output.txt`: the canonical toy numbers.
- **Known discrepancy, say it plainly where PPO's knobs appear:**
  - Field Guide §3.6.1 starts from 4 epochs; its §3.4.5 code uses minibatch 512 and entropy 0.01 (§3.6.1 itself names neither).
  - SB3's defaults, which your rover's `train_rover.py` and Lab 1 used, are n_epochs 10, batch_size 64, n_steps 2048 per env, ent_coef 0.0, clip 0.2 and gae_lambda 0.95.
- The gentle Part III edition (`textbook/gentle/ch08…ch13`) is where Card 10 points. Use its section numbers ("Gentle §8.6") after checking the h2 titles there.
