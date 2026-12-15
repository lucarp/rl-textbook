
######## COHERENCE — summary
I read the frontmatter and Chapters 8–13 in order, as HTML. In the PDF I checked the first two pages of every chapter, the how-to-read page, and the figure pages for Fig 8.3, 8.5, 8.7, 9.4, 10.3, 10.4, 10.5, 10.6, 11.5, 12.3, 12.5, 12.6, 13.4 and 13.6; the 60 dpi renders are in /tmp/claude-1000/s/282169807891/scratchpad/audit-coh/.

**What is sound across the book:**
- Every canonical number matches UNIFIED.md. I re-ran the perfect-network machine for the ten-step landings quoted in Sections 8.4, 8.5 and 11.4, and they agree.
- Every "Field Guide §N.x" pointer resolves to a real heading in the renumbered full edition.
- The two pools are always labelled in words and never merged.
- Section 9.1 has the required bridge sentence between the two mixes.
- Every section ends with a takeaway, and every key equation has a "Reading it aloud" box.
- The "dial" appears only in Chapter 13.

**The cross-chapter defects that matter:**
- **Critical:** the flow policy, which Chapters 8, 10 and 11 (and Section 12.2) say almost never hits the mug (0.04%), suddenly hits it on 3 of 6 attempts in Sections 11.5 and 12.3, with no reason given beyond "early in training".
- The toy's scene changes. Chapter 8 has the handle pointing away and the arm reaching past; Chapters 12–13 have a grasp, with the handle pointing right.
- The word "score" is used for four or five different things.
- Chapter 10 juxtaposes three "temperatures", two of them credited to LeHome with different values.
- Chapter 13 opens as if Chapter 12 had left the problem unsolved, but Chapter 12 had closed it and handed off.
- Section 10.1's "3 big steps miss" is not the sampler Chapter 9 taught, which landed cleanly.
- Section 12.3 re-teaches Section 10.6's weighted loss with no back-reference.
- Section 12.2 re-derives Section 10.5's 3,600/39,600 bill, with a second figure.
- Section 13.3 calls the Euler-step equivalence "Section 10.4's shortcut", but in Chapters 9–10 "shortcut" means the failed one-jump sampler.

**Polish:**
- 4 of the 5 "If you want the why" box titles render garbled in the PDF.
- Repeated openers and repeated analogies.
- Vocabulary drift ("noise level", "sample", "k", "best guess").
- Latency figures that drift between chapters.
- Spreadsheet-like number density in Chapters 11 and 13.
- Some frontmatter promises are overstated.
- Quote style and closing format differ between chapters.

[coh0] CRITICAL ['Ch8', 'Ch10', 'Ch11', 'Ch12'] @ Ch12 §12.2 first paragraph ("It learned both swings, so its samples go around the mug on either side instead of into it") vs §12.3 first paragraph ("Early in training, the flow policy made six attempts on the real arm… Three hit it"); Ch11 §11.5 ("Of the six attempts on the arm that Section 12.3 works with, three clear it, so the success head's honest guess… is 0.5"); Ch12 §12.1 ("Both worlds in this chapter share one critic, and it puts the usual outcome… at 0.5").
  PROBLEM: Chapters 8, 10 and 11 build one core intuition: a flow policy with a perfect network and ten steps lands in the mug only 0.04% of the time (§8.5, §10.4, and §11.4's "only 0.04% end in the mug"). §12.2 restates it. Two pages later the same flow policy hits the mug on 3 of 6 attempts. §11.5 builds the success head and the 0.5 usual outcome on that 50%, with no reason at all; §12.3 offers only "early in training". The reader's main takeaway from Ch8–11 looks false exactly where the RL chapters need a policy that fails. §12.1 also gives Ch8's Gaussian the same 0.5 usual outcome, although Ch8 §8.2 says it clears 55.4%.
  FIX: When Pool A first appears (§11.5), and again in §12.3, add: "These attempts come from a real, half-trained network early in fine-tuning, not the perfect network of Chapters 8–10, which almost never hits the mug. Closing that gap is RL's job." In §12.2 change the sentence to "It can represent both swings, so once well trained its samples go around the mug…". In §12.1 add: "(the Gaussian itself would clear about 55%, Section 8.2; both worlds get the critic's 0.5 so that only the update rule differs)."

[coh1] MAJOR ['Ch8', 'Ch12', 'Ch13'] @ Ch8 §8.1 ("A mug sits on the table with its handle pointing away, and the robot must reach past it"); Ch12 §12.1 ("the swing cleared the mug and the arm grasped it"); Ch13 §13.1 ("The mug's handle points to the right. Right swings close the fingers on the handle, and the +1.0 swing lands on it squarely").
  PROBLEM: The toy's scene and task change without notice. The handle moves from pointing away to pointing right, and the task changes from reaching past the mug to grasping it. Ch13's critic scores (why right swings are better) rest entirely on the right-pointing handle, so a reader who remembers Ch8 finds them arbitrary. The full edition (Field Guide §8.2) frames the toy as a grasp with the handle pointing away.
  FIX: Fix the scene once in §8.1: "the robot must swing around the mug's body to grasp it", leaving the handle unspecified. In §13.1 write "Now add a detail Chapter 8 left out: the handle points to the right." In §12.1 write "grasped the mug".

[coh2] MAJOR ['Ch8', 'Ch9', 'Ch10', 'Ch12', 'Ch13'] @ Ch8 §8.6 title "The price: no cheap score" and §8.1 "Scoring an action"; Ch9 Go deeper "an uphill arrow (the score)"; Ch10 §10.3 calc "score = the average squared gap"; Ch12 §12.1 KE1 "PPO's score = min(ρA, clip(ρ,0.8,1.2)A)" and §12.3 "PPO's score is built out of the probability itself"; Ch12 §12.2 takeaway "A flow policy cannot score its actions cheaply… even a free score would push chunks off the road"; Ch10 §10.6 "a critic has scored the six demos"; Ch13 §13.1 table row "Critic's score".
  PROBLEM: "Score" means a log-probability (Ch8, §12.2), PPO's clipped objective (§12.1, §12.3), a loss value (§10.3), the diffusion score function (Ch9), and a critic's advantage estimate (§10.6, Ch13). Ch12 uses two meanings two sections apart, and Ch13 a third on its first page. It is the pivotal word of the RL chapters: the score PPO needs versus the score the critic gives.
  FIX: Reserve "score" for the critic's number (§10.6, Ch13). Elsewhere:
- Ch8 §8.6: "The price: no cheap likelihood", and "checking how likely an action was".
- Ch12 KE1 label: "PPO's objective" (or "this action's term").
- §12.2 takeaway: "cannot say cheaply or steadily how likely its actions were".
- §10.3 calc: "cost".
- Ch9 Go deeper: drop "(the score)" or write "the score function, a different use of the word".

[coh3] MAJOR ['Ch8', 'Ch10', 'Ch12'] @ Ch10 §10.4 LeHome box ("Two tuned inference knobs act on the draw. A noise temperature, tuned to 0.7–0.9"), then §10.5 rig box ("the target, the actor loss and the temperature loss"), then §10.6 ("Use temperature 1, LeHome's setting"); Ch8 §8.1 reminder ("the temperature's loss").
  PROBLEM: Three different temperatures appear within two sections: the sampling-noise width, SAC's entropy weight, and AWR's sharpness. Two are credited to LeHome with different values (0.7–0.9 and 1), so the reader cannot tell which number is "LeHome's temperature". The disambiguation only arrives in Ch12: the §12.4 table says "no relation to AWR's temperature", and §12.5 says "a third kind of temperature".
  FIX: Disambiguate at the first collision.
- §10.6: "temperature 1, LeHome's setting for this weight (not the 0.7–0.9 noise temperature of Section 10.4's LeHome box)".
- §10.4 LeHome box: "a noise temperature (how wide the draw is; unrelated to AWR's temperature in Section 10.6)".
- Ch8 and the §10.5 rig box: "SAC's entropy temperature".

[coh4] MAJOR ['Ch12', 'Ch13'] @ Ch12 end of §12.3 ("a second way… and it keeps every failure at full strength. Tell the policy… how good each attempt was; Section 13.1 starts there") and end of §12.5 ("Chapter 13 takes the second road from Section 12.3… it tells the flow policy how good the attempt was"); Ch13 opening ("Chapter 12 left a gap: the generative policies of Chapters 9 to 11 cannot cheaply say how likely an action is… This chapter fills the gap with RECAP").
  PROBLEM: Ch12 closes the gap (weighted imitation replaces PPO) and announces Ch13 as a second road. Ch13 instead opens as if Ch12 had left the problem unsolved, restating Ch12's premise rather than picking up its handoff. Ch12 also promises "attempts" and "every failure at full strength", but Ch13 switches to Pool B: six demonstrations that all clear the mug, with no failures, only "not good" swings.
  FIX: Open Ch13 with the handoff: "Chapter 12 replaced PPO's ratio with weighted imitation and pointed to a second road: hand the advantage over as an input instead of a weight. That road is RECAP…". Change Ch12's two forward sentences to "how good each recorded action was (Chapter 13 uses six demonstrations scored by a critic)" and "keeps every recorded action at full weight".

[coh5] MAJOR ['Ch9', 'Ch10'] @ Ch10 opening bullet 1 ("its road from noise to action bends, so naive big steps miss, and it needs a second sampler (DDIM)"); Fig 10.1 box 1 ("3 big steps: 0.71, not 1.0"); the §10.1 calc block ("directions from a tinier nudge… 1.1768… 1.4472") and Fig 10.2.
  PROBLEM: In Ch9 the reader ran three big steps on the diffusion road and landed cleanly on +0.83 (§9.3), and §9.4 said "The fix is DDIM, and you have already run it." Ch10 now shows three big diffusion steps missing (+0.71) with a step the reader never saw: holding the road's slope, measured by a "small nudge". It never says that Ch9's re-mix step would land exactly on +1.0 for this single pair, so the reader is told Ch9's sampler fails when the failing step is not Ch9's. It also oversells the gain that §10.4 later calls "real but modest". The block is the densest chapter opening in the book: 11 lines, two roads, two nudge sizes (1.18 vs 1.1768) and four decimals.
  FIX: In §10.1 add: "This is not what Section 9.3 did. Chapter 9's re-mix stays on the bent road by rebuilding the point from the mix at every level; that bookkeeping is the price. A plain step that holds its direction, the kind Section 8.5's machine takes, misses (+0.71)." Relabel Fig 10.1 box 1 "a plain step misses a bent road". Split the calc into two short blocks (bent road, straight road) and drop the "tinier nudge" four-decimal values.

[coh6] MAJOR ['Ch10', 'Ch12', 'Ch13'] @ Ch10 §10.6 (reminder "AWR's weights" plus the display loss = weight × ‖v_θ(a^u,u,o) − (a − z)‖², weight = e^{advantage/temperature}); Ch12 §12.3 (reminder "advantage-weighted regression", KE2 w = exp(A/temperature), KE3 loss = w × (v − (a − z))²); Ch13 §13.1 reminder "the advantage and AWR's weights".
  PROBLEM: The weighted flow-matching loss is shown in §10.6. §12.3 then presents it as "The fix", with two key equations, and never mentions §10.6. AWR's weight is re-taught in three reminder boxes in near-identical words ("e raised to the advantage divided by a temperature… more/above 1 for better-than-usual"). Read in order, it looks like repetition, and the reader cannot tell what §12.3 adds.
  FIX: In §12.3, before KE2, add: "Section 10.6 previewed this weight on the critic's scores at temperature 1; here it is on the arm's attempts at 0.5." Before KE3 add: "This is Section 10.6's weighted loss, now worked by hand." Trim §12.3's reminder to the sharpness point, and §13.1's to the pointer plus 88.1% / 4.0%.

[coh7] MAJOR ['Ch8', 'Ch10', 'Ch12'] @ Ch12 §12.2 Failure 1 (about 400 words, with the calc block, Fig 12.3, the bakery analogy, and "This edition counts 10 epochs, SB3's default…; Field Guide §10.6 counts 4"); Ch10 §10.5 (Fig 10.6 right panel, the calc, "This edition uses SB3's default of 10 epochs…", and "The per-step ratio is not expensive. It is undefined."); Ch8 §8.3 and §8.6 ("no probability for its 17th action").
  PROBLEM: The 3,600 / 39,600 bill is derived twice, with two figures that show the same boxes, and the 10-epoch note appears twice. UNIFIED §3 caps the §12.2 recap at 150 words. In the other direction, §10.5 fully teaches "no per-step ratio inside a chunk", which §12.2 owns, and Ch8 says it twice. The reader meets the same argument in three chapters.
  FIX: Cut §12.2 Failure 1 to a recap: "Section 10.5 counted the bill: 3,600 backward passes per log-probability for a LeHome chunk, 39,600 per chunk per PPO update, against 11 formulas for a Gaussian." Drop Fig 12.3 and the calc, or replace them with a pointer to Fig 10.6. Keep the per-step-ratio argument in §12.2, and shorten §10.5's version to one sentence ending "Section 12.2".

[coh8] MAJOR ['Ch9', 'Ch10', 'Ch13'] @ Ch13 §13.3.2 ("Here are the four steps by hand, and Section 10.4's shortcut makes them easy"); Ch10 §10.4 ("Here is a tempting shortcut. The training lines are straight, so one step should do. It does not."); Ch9 Fig 9.4 caption and §9.4 ("the one-jump shortcut").
  PROBLEM: In Ch9 and Ch10, "shortcut" always means the failed one-jump sampler. Ch13 uses "Section 10.4's shortcut" for the equivalence "move = gap ÷ steps left". A reader who looks back lands on the idea that fails.
  FIX: Rewrite as: "Section 10.4 showed that each Euler step is Chapter 8's move, the gap divided by the steps left, which makes them easy to do by hand."

[coh9] MINOR ['Ch8', 'Ch12'] @ Ch12 Fig 12.5 legend ("Dashed square: both steps inside the mug") and §12.2 text ("(+0.61, +0.19)… the first step just clears the mug, and the second swerves back into it"); Ch8 Fig 8.5 caption ("the shaded cross is where either step hits the mug").
  PROBLEM: The same two-step chunk plane marks collisions two different ways. In Ch8, any chunk with one step in the band sits in the red cross; in Ch12 only the central square is marked. The example push (+0.61, +0.19) hits the mug at step 2 but is drawn outside every marked region, so the figure does not show the failure the text describes.
  FIX: Redraw Fig 12.5 with Fig 8.5's shaded cross (both bands), and say "the shaded cross, as in Figure 8.5".

[coh10] MINOR ['Ch8', 'Ch10', 'Ch12', 'Ch13'] @ PDF pp. 8, 46, 82 and 101 (deeper boxes in §8.2, §10.3, §12.3 and §13.5): "IF YOU WANT THE WHY: THE SHAPE OF THAT CURVEptional, safe to skip". p. 18 (§8.5) renders correctly. The CSS is at /mnt/Storage/projects/rl/textbook/build/build_gentle.py line 54 (.box.deeper .box-title::after).
  PROBLEM: The ::after label loses " · o" in 4 of the 5 deeper boxes. The box the frontmatter advertises as "If you want the why" therefore carries a garbled tag in four of the six chapters.
  FIX: Use explicit non-breaking spaces in the content ("\00A0\00B7\00A0optional, safe to skip"), or emit the label as a span in the HTML. Re-check all five pages after rebuilding.

[coh11] MINOR ['Ch8', 'Ch9', 'Ch10', 'Ch12'] @ Ch8 and Ch9 opening lines ("You will find … strange for about ten minutes, and then obvious. Everyone does."). SAC's three uses of the log-probability, stated in the Ch8 §8.1 reminder, the Ch10 §10.5 rig box, the Ch12 §12.5 main text and the Ch12 §12.5 rig box. The "random input → the average" obvious try, run in Ch8 §8.4, Ch9 §9.1 and Ch10 §10.2.
  PROBLEM: Read in order, these feel copy-pasted: the same opener twice in a row, the same SAC fact four times (twice in Ch12), and the same failed one-shot generator three chapters running.
  FIX: Keep the opener in Ch8 only, and start Ch9 with its second paragraph ("Chapter 8 ended with a demand and a half-built machine…"). State SAC's three uses once (Ch8) and point to it elsewhere; drop it from Ch12's rig box. Compress the §9.1 and §10.2 obvious tries to one sentence each, ending "(Section 8.4)".

[coh12] MINOR ['Ch8', 'Ch10', 'Ch11', 'Ch12'] @ Ch10 §10.5 ("roll a lump of dough… you must replay every pass") and Ch12 §12.2 ("a bakery that bakes a fresh cake… measuring how each step reshaped the dough"); Ch8 §8.4 ("a stamping machine and a QA inspector") and Ch12 §12.2 ("A Gaussian is like a lookup table"); Ch11 §11.2 ("Attention is a soft dictionary lookup").
  PROBLEM: The flow log-probability gets two dough analogies. "Draw versus score" gets two different analogies (stamping machine, then lookup table), and the "lookup" image was used for attention one chapter earlier.
  FIX: In §12.2 recall the earlier images instead of inventing new ones: "Section 8.4's stamping machine has no inspector, and Section 10.5's dough must be re-rolled pass by pass for every action you score." Drop the bakery and lookup-table analogies.

[coh13] MINOR ['Ch9', 'Ch10'] @ Ch10 §10.4 comparison table ("Network calls in practice | about 100 to 1,000 (DDPM)"; "Randomness while sampling | fresh noise at every DDPM step | none after the first draw") and the paragraph "One more property, and it matters later. After the first draw, nothing in the loop is random."
  PROBLEM: Ch9 §9.4 taught that DDIM is deterministic ("All the randomness lives in the start draw") and that DDPM walks 100 levels; 1,000 never appears in Ch9. The table compares flow matching only against DDPM, which contradicts what the reader just learned and makes determinism look new to flow matching.
  FIX: In the diffusion column write "100 (DDPM, Section 9.4); about 10 with DDIM" and "fresh noise at every DDPM step; none with DDIM". Change the paragraph to: "As with DDIM (Section 9.4), after the first draw nothing in the loop is random."

[coh14] MINOR ['Ch8', 'Ch9', 'Ch10', 'Ch11'] @ Ch8 §8.5 ("The noise level… runs from 1, all draw, down to 0"); Ch9 symbols line ("k the noise level (0 is clean, 100 is pure noise)") and the §9.3 table column / Fig 9.4 label "sample"; Ch10 §10.2 ("Flow time is Section 8.5's noise level run backwards"); Ch10 §10.4 code ("for k in range(num_steps): … v_theta(a, k / num_steps, o)"); "best guess" naming μ in Ch8 §8.1–8.2 but â in Ch9 KE3; Ch11 §11.2 ("not SAC's Q-function, a step count or a value function").
  PROBLEM: Several words shift meaning between chapters:
- "Noise level" is a share (1 → 0) in Ch8 but a 0–100 notch in Ch9, with no bridge; Ch10 then uses the Ch8 meaning right after Ch9's.
- Ch9 calls the value in progress the "sample", while Ch8 and Ch10 keep "sample" for the output and "point" for the value in progress.
- Ch10's code reuses k, Ch9's noise level that counts down, as a step index that counts up to flow time.
- "Best guess" names μ in Ch8 and â in Ch9.
- Ch11 warns that K is not "a step count", a use this edition never made.
  FIX: - §9.1: add one clause: "Chapter 8's noise level was the noise share itself; here a level is a numbered notch, and the schedule gives its shares."
- §9.3: use "noisy action" in the table and Fig 9.4.
- Ch10 code: write `for i in range(num_steps)`.
- Ch9 KE3 label: "the guess".
- Ch11: drop "a step count".

[coh15] MINOR ['Ch8', 'Ch9', 'Ch11'] @ Ch8 §8.3 ("Say a big model takes 100 ms per call… One call per one-second chunk keeps the GPU busy 10% of the time"; "LeHome's policy plays 3 to 5 of its 30"); Ch8 §8.6 ("One draw now costs ten network calls"); Ch9 §9.5 ("0.1 s for ten DDIM calls") and Ch9 LeHome box ("only the first 3 to 5 actions run"); Ch11 §11.6 ("the first 5 of 30 actions… 167 ms").
  PROBLEM: By Ch8's own numbers, a ten-call chunk takes 1 s at 100 ms per call. Replanning every 3–5 actions also means several decisions per second, not one. So the "10%" contradicts §8.6 and Ch11's six-replans-per-second budget. Ch9 then uses 10 ms per call, and Ch8/Ch9's "3 to 5" becomes a fixed "5" in Ch11 without comment.
  FIX: §8.3: "Say one decision, all its network calls together, takes 100 ms (for illustration). Replanning every 5 actions at 30 Hz leaves 167 ms per decision, so it fits; calling every step would not." §11.6: "the first 5 of 30 (LeHome tunes 3 to 5 per garment; we use 5)".

[coh16] MINOR ['Ch8', 'Ch9', 'Ch10', 'Ch13'] @ Ch9 §9.2 ("This is where Chapter 8's perfect-network guesses come from"); Ch8 §8.4 ("A draw of −0.5 becomes a left swing at −0.90", with ten steps) vs Ch10 §10.3 and Ch13 §13.3 (−0.91 after four steps, −1.00 exactly).
  PROBLEM: Ch8's guess column (0.10, 0.34, 0.87) comes from the straight-line mix, so the reader cannot reproduce it with Ch9's square-root shares; Ch8's own deeper box says Section 10.3 handles that mix. Separately, −0.5 lands at −0.90 after ten steps in Ch8 but at −0.91 after four steps in Ch10/13, so more steps appear to do worse.
  FIX: §9.2: "The same formula with Section 8.5's straight-line shares gives Chapter 8's guess column; Section 10.3 does it." §8.4: quote −0.5's exact landing ("a left swing near −1.0"), or use a different example draw.

[coh17] MINOR ['Ch11', 'Ch13'] @ Ch13 §13.3.2 calc ("−0.2301 ÷ 2 = −0.11505 / rounds to −0.1151" and "The tables keep 4 decimals and round halves up"); Ch13 §13.1 (the AWR table with 0.1653 … 36.5982, then a calc block that re-lists the same six four-decimal weights); Ch11 §11.6 ("(Field Guide §11.7 rounds before adding and prints 3.74 and 4.88.)").
  PROBLEM: These are the spreadsheet-like moments that EDITOR E1 warns about: rounding bookkeeping on a fifth decimal, the same weights printed twice, and a side-road about how the other edition rounds. In the later chapters they break the lighter style the reader got used to in Ch8.
  FIX: Ch13 runs: use 3 decimals, and drop the "rounds to" lines and the rounding sentence. §13.1: keep the table and reduce the calc to "sum 43.80; +1.0 gets 83.6%; right swings 95.3%". Delete the §11.7 parenthesis.

[coh18] MINOR ['Frontmatter', 'Ch10', 'Ch11', 'Ch12', 'Ch13'] @ Frontmatter "How to read" bullets: "Each method is run on it by hand, with every number shown"; "Each idea comes in four steps: first in words, then as a picture, then with the example's numbers"; "A green Quick reminder box re-explains the needed piece of Chapters 1–7".
  PROBLEM: Three how-to-read promises are not kept:
- Several toy numbers are honestly labelled as computed by machine: Ch11 §11.4's arrows, Ch13 §13.3's guesses, Ch10 §10.5's slopes, Ch9 §9.3's 0.2208 and Ch13 §13.5's 4,000 draws. "Every number shown" overpromises.
- Numbers often come before the picture: the §10.1 calc before Fig 10.2, the §11.2 table before Fig 11.3, the §12.1 table before Fig 12.2, and the §13.1 table before Fig 13.2.
- Ch11 §11.3's "Quick reminder: the loss for a predicted word" teaches new language-model material, not a Chapters 1–7 idea. It also comes after §11.1 has already used it ("jumps from 0.51 to 1.61").
  FIX: Reword the bullets to "run on it by hand, every step shown; where a number needs a computer (a perfect network's guess, a count over thousands of draws), the text says so" and "in words, with a picture and the example's numbers, and only then an equation". In Ch11, move the word-loss explanation into §11.1's main line, and keep only the PPO log-probability link in the reminder.

[coh19] MINOR ['Ch10', 'Ch11', 'Ch13'] @ Ch10 §10.4 table ("Who uses it | … π*0.6, LeHome") and §10.6 ("π*0.6 adds a literal piece of text"); Ch11 §11.5 ("π*0.6, the next model in the family"); Ch13 opening ("π*0.6, Physical Intelligence's robot model of Section 13.6").
  PROBLEM: The model is used in Ch10 before it has been introduced, is introduced in Ch11, and is then re-introduced in Ch13 as if new.
  FIX: §10.6: "π*0.6, the newest model in the π family (Section 11.5)". Ch13 opening: "π*0.6, which you met in Sections 10.6 and 11.5".

[coh20] MINOR ['Ch12', 'Ch13'] @ Ch13 papers box ("The dial is β in π*0.6 (above 1, it pushes away from 'Advantage: negative')") and §13.5 ("π*0.6 mixes against not good"); Ch12 §12.2 Failure 3 and Ch13 §13.3.1 ("pushing samples away shoves them off the narrow set of sensible motions").
  PROBLEM: Two chapters teach that pushing away is what breaks flow policies. Then π*0.6's dial "pushes away", with no word on why that is different.
  FIX: In §13.5 add: "This 'away' is not Section 12.2's: it steers between two arrows the network learned from recorded data, at sampling time, instead of lowering a probability in training. Turned too far it does leave the data, which is the variety cost below."

[coh21] MINOR ['Ch8', 'Ch9', 'Ch10', 'Ch11', 'Ch12', 'Ch13'] @ Quote style: Ch9 and Ch13 use curly quotes and apostrophes, while Ch8 and Ch10–12 use straight ones (visible on PDF p. 21 vs p. 38). Symbols line: "Symbols in this chapter:" in Ch8, 9, 11 and 12, but "Symbols in this chapter. New: … Reused: …" in Ch10 and Ch13 (bold in Ch13). Closing bridge: Ch8 "Next." after Go deeper; Ch10 "Next," before Go deeper; Ch11 inside Go deeper; Ch12 inside §12.5 before its takeaway; Ch9 only inside its LeHome box ("Read Chapter 10 as the same plan…"). Checkpoints: Ch9 "If not, re-read Section 9.x" vs "(Section N.x)" elsewhere.
  PROBLEM: Small format shifts make the six files read as if different authors wrote them.
  FIX: Normalize to one quote style, one symbols-line form ("Symbols in this chapter. New: … Reused: …"), one checkpoint form, and a "Next." line after Go deeper in Ch8–12. Ch9 needs one added, e.g. "Next. Chapter 10 straightens the road…".


######## REFS — summary
I ran all seven checks with scripts over ch08–ch13 and the frontmatter, and edited no project file. Nothing critical turned up. There is one major notation finding and ten minor ones.

(6) check_gentle.py exits 0 and flags nothing. Per chapter (words / inline TeX / displays / key-eqs / figures):
- ch08: 6484 / 16 / 3 / 3 / 7
- ch09: 6470 / 37 / 3 / 3 / 6
- ch10: 6445 / 18 / 5 / 3 / 6
- ch11: 6483 / 29 / 4 / 3 / 8
- ch12: 6372 / 28 / 4 / 3 / 8
- ch13: 6407 / 23 / 4 / 3 / 7

(7) Ids and figures pass.
- 40 ids across the frontmatter and all six chapters, with no duplicates.
- All 42 figures are captioned "Figure N.k —" and numbered without gaps (8.1–8.7, 9.1–9.6, 10.1–10.6, 11.1–11.8, 12.1–12.8, 13.1–13.7).
- No `<svg>` sits outside a `<figure>`.
- The built PDF (103 pp) is newer than every source, shows no raw TeX, and renders all 42 captions.

(5) Frontmatter.
- The six contents titles match the h1s exactly.
- Every box name the how-to-read text gives exists under that name: Reading it aloud ×18, Words you will hear ×6, LeHome ×6, On your rig ×7, Pitfalls ×6, Checkpoint ×6, Quick reminder ×10, If you want the why ×5.
- The CSS does make the reminder box green and the deeper box dashed.
- One gap: the text never mentions the papers-and-code box (see findings).

(1) Cross-references.
- All 248 "Section N.x" refs resolve, and their targets hold what the sentence says (spot-checked, including 8.5's +0.83, 9.1's mixes, 10.3's −0.5 → −1.0, 10.5's −1.30, 11.6's 167 ms / 783 tokens, 12.4's six collisions, 13.5's "none" tag).
- Every forward and back reference in UNIFIED §6 is present in its source section.
- Every non-caption Figure ref points to the right figure.
- Every Field Guide §-ref exists in textbook/chapters and is on the claimed topic, e.g. §8.3.1, §6.4.3, §5.5, §9.4.1, §10.3.1, §10.6, §11.7 (3.74 / 4.88), §15.3.4, §14.6, §13.4.3.
- Three Chapter attributions for Ch1–7 are slightly off (see findings).

(3) Every C7 grep term (UNIFIED §7) was run and none produced a violation.
- No hits: K =, 0.554, 18,000, 4 epochs, 0.03%, "flow time 0.3", #fbeeee, 4,608,000, 1,280.
- The hits that remain are sanctioned: "blend" means the guess or chunk blending, never the Ch12 point; "dial" is ch13-only; \beta and β/α/ε/τ/λ/η appear only in papers boxes; 52.1% outside ch08 appears only at ch09 L724 (amendment 6) and ch10 L592/627 (D16); every #f8efe8 is a noise, tag or token box, never a mug band.

(4) Notation.
- The symbols lines match the UNIFIED counts.
- No banned symbol (x_0, x_k, ε, ε_θ, t, α_k, β_k, σ_k, η, r_t(θ), 1±ε, L^CLIP, Â_t, β, λ) appears in a main line or an SVG label; all are confined to papers boxes.
- No symbol is used before its introducing chapter.
- Two-meaning problems are listed below.

(2) Shared numbers. I recomputed them in Python (un_lib from unified_numbers.py) and all match, with correct rounding:
- Ch8–10 core: 44.6%, 1.0132; the 4-step trace 0.225 / 0.184 / 0.264 → 0.869 and ten steps → +0.83 / 0.834; exact path → +0.80.
- Ch8 scoring: −1.419, ratio 1.63, −1.30 at 0.87; 99.5%, −1.34, sixths at ±0.43 / ±0.97.
- In-mug sweeps: 52.1 / 19.0 / 7.6 / 3.0 / 0.04 and 52.5 / 22.0 / 10.8 / 5.5 / 0.25 / 0.00.
- Ch9: Figure 9.3 guesses (0.062 / 0.154 / 0.302, 0.185 / 0.4375 / 0.7415, 0.8116 / 0.8818 / 1.012); 97.2 / 51.8 / 0.3; 0.185 / 0.111 / 0.37.
- Ch10: curved-road Euler steps −0.1667 / +0.2256 / +0.708; stretches 0.750 / 0.816 / 1.362 / 0.340 → 0.2834 and density 1.35; 3,600 / 39,600.
- Ch11 and Ch12: 3.746 / 3.932 / 37.7 / 4.86 / +24%; left run −0.947; heights 0.2883 / 0.3304 / 0.3642; the PPO and AWR weights and shares.
- Ch13: the hand tables (−0.375 / −0.3062 / −0.4213 / −0.9090 and −0.2375 / −0.0013 / +0.2324 / +0.8583); arrows +0.41 / +0.97 / −2.67 / +1.47; dial table 50 / 75 / 92.4 / ~98 with landings −0.91 / +0.86 / +0.97; percentile cuts −0.05 / +0.20 / −0.48 / +0.40.

All scripts are in /tmp/claude-1000/s/282169807891/scratchpad/.

[ref0] MAJOR ['ch08', 'ch09'] @ ch08-why-gaussian-fails.html L302 (key-eq 2) and L305; symbols line at L94
  PROBLEM: Key equation 2 names the six demos a_1 … a_6, so the subscript on a counts demos. From Chapter 9 on, the subscript on a is the noise level: a_0 is the clean action and a_k the noisy one at level k. A reader who meets a_1 in Ch8 as 'demo 1' meets a_1 in Ch9 as 'the action at noise level 1'. This collides with the Part's central diffusion notation. Separately, ch08's symbols line (L94) says everything else is in words, yet a_1…a_6 and μ_best are TeX symbols it does not list.
  FIX: Write the numerator in words, e.g. \frac{\text{demo}_1 + \dots + \text{demo}_6}{6} or \text{(sum of the six demos)}/6, and change L305 to match. Alternatively keep μ_best and add it to the L94 symbols line, but drop the a_i subscripts either way.

[ref1] MINOR ['ch08', 'ch10'] @ ch08-why-gaussian-fails.html L617 (key-eq 3, \underbrace{a}_{\text{current point}}, a_{\text{next}}) and its reading at L620
  PROBLEM: Key equation 1 of ch08 and the L94 symbols line define a as the action (the approach angle). Key equation 3 reuses a for the sampler's current point and introduces a_next. Within ch08, a therefore means two things. Ch10 later separates the two on purpose, a^u for the point and a for the action, so the Ch8 usage also clashes with Ch10.
  FIX: In KE3 and L620 write \text{point}_{\text{next}} = \text{point} + \frac{1}{\text{steps left}}(\hat a - \text{point}), or use a word-only label, so that a keeps one meaning (the action) throughout Part III.

[ref2] MINOR ['ch08', 'ch09', 'ch11'] @ ch11-vla.html L880 (On your rig box: 'Set n_action_steps to about 5 to 10 so it replans as LeHome does') vs ch08 L353 ('LeHome's policy plays 3 to 5 of its 30') and ch09 L852 ('only the first 3 to 5 actions run')
  PROBLEM: Ch8 and Ch9 give LeHome's execution length as 3 to 5 actions; the digest's n_e is 5/5/3/3. Ch11's rig box ties a range of 5 to 10 to the phrase 'as LeHome does'. A reader will read this as LeHome's count, which contradicts the other two chapters. The intended point is probably a similar replanning interval at the rig's 10 Hz.
  FIX: Reword to 'Set n_action_steps to about 5 to 10 (half a second to a second at your 10 Hz), so it replans often, as LeHome does with 3 to 5 of 30 at 30 Hz.' Or simply cite LeHome's 3 to 5.

[ref3] MINOR ['frontmatter', 'ch08', 'ch09', 'ch10', 'ch11', 'ch12', 'ch13'] @ frontmatter.html L63 (the paragraph 'The boxes keep their jobs from the full edition: …')
  PROBLEM: The how-to-read list names Reading it aloud, Words you will hear, In the LeHome solution, On your rig, Pitfalls, Checkpoint, Quick reminder and If you want the why. It never mentions the 'When you open the papers and the code' box, which is in all six chapters (class jargon). This is also the only place the banned paper symbols (ε, β, x_k …) may appear, so readers are not told what that box is for.
  FIX: Add one clause: '…and When you open the papers and the code, which translates this book's words and symbols into the papers' notation and points at the code.'

[ref4] MINOR ['ch08'] @ ch08-why-gaussian-fails.html L142 (gift 3: 'SAC's actor can push gradients through the action itself (Chapter 5)')
  PROBLEM: In the 18-chapter numbering, SAC is Chapter 6. Chapter 5 is off-policy actor-critic and TD3, where the reparameterization trick is taught. The sentence names SAC but cites only Chapter 5.
  FIX: Change to '(Chapters 5–6)', or to 'SAC's actor (Chapter 6) can push gradients through the action itself, the reparameterization trick of Chapter 5.'

[ref5] MINOR ['ch11'] @ ch11-vla.html L622 (box title 'Quick reminder: value, Q and advantage (Chapters 3–6)')
  PROBLEM: The full edition defines value, Q and advantage in §1.3.1 (Chapter 1). Chapters 3–6 use them; they do not introduce them. The reminder box's job is to point to where an idea was taught.
  FIX: Change to '(Chapter 1; used in Chapters 3–6)' or '(Chapters 1 and 3–6)'.

[ref6] MINOR ['ch10'] @ ch10-flow-matching.html L814 ('An action's advantage is how much better it did than the policy usually does in that state (Chapter 3)')
  PROBLEM: The definition of advantage is credited to Chapter 3. The full edition defines it in §1.3.1 (Chapter 1); Chapter 3 introduces GAE, its estimator.
  FIX: Change to '(Chapter 1; Chapter 3 estimates it with GAE)' or simply '(Chapter 1)'.

[ref7] MINOR ['ch10', 'ch12', 'ch13'] @ ch10-flow-matching.html L209 (key-eq 1, \Big\lVert … \Big\rVert^2) and L819 (display, \big\lVert … \big\rVert^2)
  PROBLEM: Ch10 writes the flow-matching loss with norm bars ‖·‖². Ch12 and Ch13 write the same loss with plain parentheses (·)², the form a 1-D mug example reads naturally. The same quantity thus has two notations across chapters, and ‖·‖ appears in no symbols line.
  FIX: Either use (…)^2 in ch10 KE1 and L819, as ch12 and ch13 do, or add one sentence at first use: 'the double bars mean: square each of the 360 numbers' differences and add them up'.

[ref8] MINOR ['ch11'] @ ch11-vla.html L69 (symbols line) vs L454 (inline use of a^u, u and o)
  PROBLEM: Ch11's symbols line says Chapter 10's flow symbols appear 'in one display only'. Yet a^u, u and o are also used inline in the prose at L454. The claim is slightly false.
  FIX: Change to 'only around the flow display of Section 11.4', or rewrite L454's inline symbols in words ('the half-finished point at flow time u').

[ref9] MINOR ['ch11'] @ ch11-vla.html L69 (symbols line, '\(d_k\), the width of one key'), L235 (key-eq, \sqrt{d_k}), L240
  PROBLEM: UNIFIED §2 reserves k for the diffusion noise level and says k never means keys. The sanctioned d_k uses k to mean 'key', so the rule and the symbol conflict. Ch9 defines k as the noise level two chapters earlier.
  FIX: Keep d_k, since it is the standard attention notation, but add 'here the k stands for key, not Chapter 9's noise level' to the L69 symbols line. Or rename it d_{\text{key}}. Either way, also amend the UNIFIED §2.2 collision note.

[ref10] MINOR ['ch09'] @ ch09-diffusion.html L714 (Figure 9.5 SVG bar label '0%' at x=600, the 20-call bar) vs the table at L681 ('0.00%')
  PROBLEM: The same quantity is printed two ways: the figure label says '0%' and the table directly above says '0.00%'. The 10-call neighbour bar is labelled '0.25%'. EDITOR E1 asks for consistent decimal places in shared quantities, so '0%' reads as rounded differently from its neighbours. (The axis tick '0%' at L694 is fine.)
  FIX: Change the L714 bar label to '0.00%' to match the table.


######## COVERAGE — summary
The gentle Part III supports the Phase 1 gate. Gate (a), why PPO cannot train a flow VLA, is covered strongly in §8.6, §10.5 and §12.1–12.2, using the mug and the 360-number chunk. Gate (b), AWR weighting and RECAP conditioning, is covered fully in §10.6, §12.3–12.4 and §13.1–13.6. Gate (c), the off-policy item, is correctly out of scope; its SAC log-π and reparameterization pieces are touched in §8.1, §8.6, §10.5 and §12.5. Most of what Chapters 14–18 assume is present and often clearer than in the full edition: the (1 − u) marginal arrow, the per-flow-time CFG tilt, determinism, the chunk head with .detach(), gating, sampler AWR with clip ±2 and ×0.98 staleness. The code facts checked against the vendored LeRobot are correct: pi05 config lines 31–32, 36–37, 44, 81 and 87–88; diffusion defaults horizon 64 and n_action_steps 32; the reversed flow time in x_t/u_t. There are no critical findings. The three major ones: (1) Chapters 5, 7, 16 and Appendix B cite Part III by full-edition section numbers, so 'Section 10.6' lands on gentle's AWR section instead of the log-prob bill; a section map in the bridge appendix fixes it. (2) Ch17's strip recipe needs the checkpoint and TTC probes and the training-only FAST query, which gentle §11.5 never mentions. (3) The score (∇ log p) is never defined, although Ch15's CFG caveat, the Diffusion Policy paper and interviews rely on it. The minor gaps are each about one sentence: the damped baseline V = α(p̂_succ − R_acc), the words 'importance ratio' and 'interpolant', adaRMS in pi05 and LeHome, the 783-token mismatches for E6(b), EMA (absent from LeRobot's diffusion port), and the paired failure modes on the towel task. Two Ch9/Ch11 papers boxes are already over the 180-word cap, so these fixes go into main text or the word boxes. The bridge table has 41 rows, enough for a one-page appendix.

[cov0] MAJOR ['8', '9', '10', '11', '12', '13', 'frontmatter'] @ Gentle frontmatter line 17 ('When this edition says Field Guide §9.3...'), plus the planned bridge appendix. The references come from full Ch5 l.296 and Ch7 l.149 (Section 8.7), Ch7 l.150 and Ch16 l.187 (Section 10.6), Ch16 l.36 (Section 11.7), and Appendix B E6(b) l.86 (Section 11.7's walkthrough).
  PROBLEM: Full Chapters 5, 7 and 16 and Appendix B point back into Part III with full-edition section numbers. The gentle edition numbers the same material differently. Read with gentle numbers, Ch7's and Ch16's 'Section 10.6 shows it costs an integral of a divergence' lands on gentle §10.6 'What survives', which is about AWR, when the log-prob bill is in gentle §10.5. Ch16's '30 Hz (Section 11.7)' and App B's 'Section 11.7's walkthrough' point to a section gentle does not have; the material is in §11.6. 'Section 8.7' is gentle §8.6. Nothing in the gentle book warns about this, and the frontmatter only explains the 'Field Guide §' prefix.
  FIX: Add one sentence after frontmatter line 17: 'Other Field Guide chapters cite Part III by the full edition's numbers; the bridge appendix maps them to this edition's.' Open the bridge appendix with this map: full 8.1–8.3 = gentle 8.1–8.3; 8.4–8.5 = 8.4; 8.6 = 8.5; 8.7 = 8.6; 9.1–9.2 = 9.1; 9.3 = 9.2; 9.4.1–9.4.2 = 9.3; 9.4.3–9.4.4 = 9.4; 9.5 (score view) = not in this edition, see the 'score' row; 9.6 = 9.5; 9.7 = 9.6; 10.1 = 10.1; 10.2–10.3 = 10.2–10.3; 10.4 = 10.4; 10.5 = 10.4 table; 10.6 = 10.5; 10.7 = 10.6; 11.1–11.2 = 11.1–11.2; 11.3–11.4 = 11.3–11.4; 11.5 = 11.5; 11.6–11.7 = 11.6; 12.2–12.3 = 12.1–12.4; 12.4–12.6 = 12.5; 12.7 = not in this edition; 13.1 = 13.1; 13.2 = 13.2 and 13.3.3; 13.3 = 13.6; 13.4.3 = 13.5; 13.5 = 13.3–13.4. This is about 30 short table lines and costs no chapter budget.

[cov1] MAJOR ['11'] @ Gentle §11.5, the sentence 'Four heads read the current frame, and one reads a candidate chunk' and the head table (gentle_ch11 l.205–210); the Ch11 'When you open the papers and the code' box
  PROBLEM: Full Ch17 §17.3.2's strip-the-model recipe says 'Freeze the success-style heads — success, checkpoint, time-to-completion', then 'Drop ... both of the report's future-prediction queries — the training-only FAST-token query and the flow-matching Q-like query (Chapter 11 lists both)'. Full §11.5 has a box naming the checkpoint probe and the TTC probe (TTC uses a bootstrapped 30-step TD target). The gentle edition never mentions the checkpoint probe, the TTC probe or LeHome's training-only FAST query; it mentions FAST tokens only for π0.5 pre-training. Reading the LeHome loss config (ttc 0.05, checkpoint 0.001, FAST 0.01, wm_fast 0.01×3) or Ch17's recipe, Lucas meets three heads the book told him do not exist.
  FIX: Add one sentence of main text after the §11.5 table, about 40 words: 'LeHome's report lists three more heads that nothing later in this book uses: a checkpoint probe and a time-to-completion probe beside the success head, and a training-only query that predicts the next chunk as FAST tokens and is removed before the expert runs. Field Guide Chapter 17 freezes the first two and drops the third.' Do not add it to the papers box: that box is already about 184 words against a 180 cap. To pay for the sentence under the Ch11 word cap (C6), cut the 'Embodiment' line from the papers box.

[cov2] MAJOR ['9', '13'] @ Ch9 'Words you will hear' box (gentle_ch09 l.257–261, 79 words) and the Ch13 §13.5 deeper box 'If you want the why: the counting rule and the real dial' (l.254–257)
  PROBLEM: Full §9.5 (the score view) was dropped. The gentle edition only says, in the Ch9 papers box, '§9.5 reads the same network as an uphill arrow (the score)', and never defines the score. Full Ch15 §15.4 (l.87) bases its CFG caveat on it: 'diffusion models, where the network estimates a score ∇_a log p ... Flow matching learns a velocity field, which is related to the score but not identical'. 'Score', 'score matching' and 'score-based model' are standard in the Diffusion Policy paper, the CFG paper and interview questions such as 'what does a diffusion model learn?'. Lucas would also miss that the noise-prediction network and the score model are the same object.
  FIX: (1) Ch9 words box, add a 33-word entry, which keeps the box at about 112 of 120 words: 'Score: the direction in which the density of noisy actions rises fastest. The noise guess is the score turned around and scaled by the noise share, so noise model, score model and denoiser name one network.' (2) Ch13 deeper box, add one sentence, keeping it under 150 words: 'Papers say this with scores: at each flow time the arrow is a fixed mix of the point and the score, so mixing arrows with the dial mixes scores.' (3) Put the symbol ∇_a log p only in the bridge appendix, because ∇ is banned in main lines.

[cov3] MINOR ['13'] @ Ch13 §13.5 deeper box (l.255–257) compared with full Ch15 §15.4.2 (l.87); bridge appendix
  PROBLEM: The two editions state CFG's justification in ways that look contradictory. Gentle says it is exact at every flow time ('the mixed arrow is the arrow of a reshaped mix of points P(point)×P(good|point)^g') and approximate only after the whole flow, because the reshaping changes as the point sharpens. Ch15 says the tilt is 'proved' for diffusion, while for flow 'the derivation is not redone'. The gentle version is the precise one. For a Gaussian straight-line path, v = a^u/u + ((1−u)/u)·∇log p_u. The arrow is affine in the score, and the coefficient on a^u does not depend on the condition, so g-mixing arrows is exactly g-mixing scores at each u. For diffusion and flow alike, what is not exact is the final sample.
  FIX: Add a two-line reconciliation to the bridge appendix: 'Field Guide §15.4's caveat about flow vs. diffusion: for this book's straight-line flow the arrow is a fixed mix of the point and the score, so the dial is exact at every flow time for both families; neither family lands exactly on the reshaped shares after the full flow (§13.5).' Separately, tell the editor that full §15.4.2 l.87 could be tightened.

[cov4] MINOR ['11', '12'] @ Ch12 papers box, the 'LeHome-isms' line ('damped baseline'), and the end of §11.5's 'What does this buy?' paragraph (l.254)
  PROBLEM: Full Ch14 §14.4–14.5 and Ch18 §18.4.3 build on V̂_t = α(p̂_succ(s_t) − R_acc,t) with α = 0.5. That is the success head minus the reward already paid in the episode, damped. Gentle §11.5 shows the success head is a value function, but only under plain terminal success. Ch12's papers box names 'damped baseline' without defining it, and R_acc never appears. In Ch18's pseudocode line val = 0.5 * (roll.p_succ_at_collection - roll.R_acc), both the subtraction and the 0.5 come with no hook from Part III.
  FIX: In the Ch12 papers box, change 'damped baseline' to 'damped baseline (the success guess minus the reward already paid this episode, halved; Field Guide §14.4–14.5)', about 15 words. To stay at the 180-word cap, drop the RECAP-expansion sentence, which Ch13 repeats.

[cov5] MINOR ['12'] @ Ch12 papers box, first line ('The PPO paper writes the ratio as r_t(θ)')
  PROBLEM: The phrases 'importance ratio', 'importance weight' and 'importance sampling' never appear in the gentle edition (0 hits across Ch8–13); it says only 'the ratio ρ'. Full Ch17 §17.4.1, which makes the async-loop argument, opens with 'Its objective is built on the importance ratio ρ_t(θ)'. Off-policy papers and interviews ask about 'importance sampling corrections' all the time.
  FIX: Rewrite the first clause as 'The PPO paper calls it the probability ratio r_t(θ); most texts say importance ratio, or importance weight' (+8 words). Pay for it with the same RECAP-sentence cut as the damped-baseline fix.

[cov6] MINOR ['10'] @ Ch10 'Words you will hear' box (l.210–216, about 105 words)
  PROBLEM: The word 'interpolant' never appears in the gentle edition; gentle calls a^u 'the point'. Full Ch10 §10.2.1 is titled 'The interpolant', Ch18 Stage B's recipe is 'sample a flow time u, form the interpolant, regress the velocity field', and LeRobot's code names the tensor x_t (modeling_pi0.py l.595, smolvla l.700). Without the term, Lucas cannot connect Ch18's recipe or the code variable to §10.2.
  FIX: Replace the 'Rectified flow' entry (the papers box already covers reflow) with: 'Interpolant: the point on the line between draw and demo; code calls it x_t.' That is net +3 words, for about 108 of 120.

[cov7] MINOR ['11', '13'] @ Ch11 'On your rig' box (pi05 config) and the Ch13 §13.6 LeHome paragraph
  PROBLEM: In LeRobot's pi05, the flow time enters each expert layer through adaptive RMSNorm: adarms_cond is used throughout modeling_pi05.py (l.75–316, layernorm_forward(..., adarms_cond[i])). pi0 instead concatenates a time embedding to each action token (action_time_mlp_in, l.434). LeHome adds its advantage vector to that same adaRMS input and gives its learned advantage token its own attention group. Full Ch13's §13.5 box says this; gentle says nothing. Lucas will meet adarms_cond the first time he opens modeling_pi05.py.
  FIX: Ch13 §13.6, one clause after the gating sentence: 'LeHome's tag is a learned token in its own attention group, plus a vector added to the expert's normalization input (adaRMS, adarms_cond in LeRobot's pi05), where the flow time also enters.' About 30 words in main text; it fits under the Ch13 word cap.

[cov8] MINOR ['11'] @ Gentle §11.6 stage-1 token count ('768 + 1 query + 12 joints + 1 garment + 1 advantage = 783 tokens', l.265)
  PROBLEM: Appendix B E6(b) warns about 'three deliberate mismatches against the book's 783-token prefix'. The released model has no advantage or garment token, stock π0 carries the robot state as one projected suffix token rather than 12 binned prefix tokens, and π0 tokenizes a prompt. Gentle §11.6 presents 783 as LeHome's count without marking which tokens are LeHome additions. A reader doing E6(b) from the gentle edition will think the wrong model is loaded.
  FIX: Add one sentence after the count: 'The query, joint-bin, garment and advantage tokens are LeHome's; stock π0 adds one state token to the suffix instead, so a released checkpoint will not print 783.' About 30 words.

[cov9] MINOR ['9'] @ Ch9 §9.5 (Diffusion Policy) pitfall or rig box. The papers box is already about 200 words, over its cap.
  PROBLEM: Full §9.4/§9.6 says EMA weights are 'not optional here; raw weights sample noticeably worse', and that GroupNorm replaces BatchNorm because BatchNorm interacts badly with EMA. Gentle drops EMA entirely (0 hits). The vendored LeRobot diffusion policy has no EMA: grepping policies/diffusion, configs and lerobot_train.py for ema/EMAModel finds nothing. So E5 run on LeRobot will sample worse than Chi et al. report, and the book gives no hint why.
  FIX: One sentence in the §9.5 pitfalls: 'Chi et al. evaluate a moving average of the weights (EMA), not the raw ones; LeRobot's port keeps none, so expect noisier samples than the paper's.' About 30 words.

[cov10] MINOR ['12'] @ Gentle §12.5 checkpoint question (l.254) compared with full §12.7 'One task, seen through both lenses'
  PROBLEM: Full §12.7 runs one towel task through PPO and then through VLA-RL, naming how each fails (PPO: reward exploits from a hand-written dense reward and slow exploration from scratch; VLA-RL: no ability to discover anything outside the data, the fence). This is a standard interview prompt. Gentle has the fence/leash analogy and the Figure 12.8 placement question, but not the paired failure modes.
  FIX: Add to §12.5's take-away or checkpoint one line asking for each family's characteristic failure on a towel fold: 'PPO exploits the dense reward it needs; weighted imitation cannot leave the fence of its data.' About 25 words.


######## GATE CHECK
- Gate (a): explain unprompted why PPO cannot train a flow-matching VLA | supported=True | Gentle §8.6 (preview: no cheap score). §10.5: stretches, 3,600 passes per log-prob, 39,600 per update at SB3's 10 epochs with the Field Guide's 4 disclosed, and the per-step ratio inside a chunk is undefined. §12.1–12.2: the ratio on the mug, the noisy Hutchinson estimate against the 0.8–1.2 window, push-away off the action manifold, and why the slope of an unaffordable number is no cheaper. §12.4: the batch goes stale in two steps. All three have checkpoint questions. | gap: Only vocabulary is missing. 'Importance ratio' is never used (see finding), and Ch7 and Ch16 cite the log-prob argument as 'Section 10.6', which is gentle §10.5 (see the section-map finding).
- Gate (b): two ways around, weighting (AWR) and conditioning (RECAP) | supported=True | AWR: §10.6 (weights at temperature 1 on the mug), §12.3 (imitation needs only a direction; the fence versus the leash), §12.4 (AWR moved into the sampler, clip ±2, e^4 ≈ 55), §13.1 (AWR's two costs). RECAP: §13.1–13.6 (tags, the Bayes counting rule, flow conditioning, percentile cut, collapse, dial g, three data streams, LeHome gating 0.5→0.1, using both). | gap: None for the gate.
- Gate (c): SAC needs log π at its own samples plus a reparameterized action; RLPD symmetric sampling and LayerNorm (out of scope for this edition) | supported=False | Partly touched: §12.5 says SAC needs log π three times, §8.1 and §8.6 cover the reparameterized draw (rsample), and §10.5's rig box covers the tanh correction as the one-dimensional change of variables. | gap: RLPD's symmetric sampling and LayerNorm are absent, which is correct: full Chapters 5–7 own them and the gentle Part III should not add them.
- Ch14: the success head as the value function; V = α(p̂_succ − R_acc), α = 0.5 | supported=False | §11.5: 'the success head is a value function', trained on outcomes, with weight 0.05. §12.4: predictions recorded at collection and never redone. | gap: R_acc and the damping are never stated; 'damped baseline' is named only in the Ch12 papers box (see finding).
- Ch14: the completion head as the shaping potential Φ (trained on successes only, regressing elapsed fraction) | supported=True | §11.5 head table: completion = 'fraction of the episode done', trained on 'elapsed fraction, successes only', weight 0.02. | gap: Its use as a potential is left to Ch14, which is fine.
- Ch14: advantages feed two nonlinear consumers (exp(A/β) and the threshold), so scale acts as a temperature; clip to [−2, 2]; GRPO anchor; staleness ×0.98 | supported=True | §12.3–12.4 (temperature, clip ±2, ×0.98 per round, GRPO named with a pointer to Field Guide §14.6); §13.4 (a percentile cut moves with the critic's scale); §13.1 (temperature trade-off at 0.5, 1 and 2). | gap: Global standard-deviation normalization before clipping is not in either edition's Part III; Ch18 introduces it itself.
- Ch15: the inpainting correction W_j(a_prev − a^u_j)/(1 − u) needs the marginal arrow = (guess − point)/(1 − u) | supported=True | §10.3 derivation (l.168–182) and checkpoint question (l.326); §10.4 sampler code. | gap: None. The names 'inpainting onset' and 'anchor length' come from Ch15 itself.
- Ch15: CFG formula ṽ = v(∅) + g[v(c) − v(∅)] and the Bayes tilt p(a|o,c) ∝ p(a|o)p(good|a,o)^g | supported=True | §13.2 (P(a|good) ∝ P(good|a)·P(a) on the mug), §13.5 (dial arithmetic, the formula, the 'pushes add as factors multiply' argument), §13.5 deeper box (per-flow-time reshaped mix, close but not exact). | gap: The score ∇_a log p is never defined, and Ch15's 'proved for diffusion' caveat needs reconciling with gentle's more precise statement (two findings).
- Ch15: noise temperature, determinism (z is the only randomness), best-of-N with the Q-like head and its success residual | supported=True | §9.3 and §10.4 (deterministic after the draw); §10.4 LeHome box (noise temperature 0.7–0.9, best-of-N 2–3); §11.5 (chunk head, target = outcome − success guess, .detach(), best-of-two, near-zero correlation that still helps). | gap: None.
- Ch16: every VLA is behavior cloning at scale; a flow's log-prob is unaffordable, which rules out HIL-SERL's SAC update; AWR sampling ∝ exp(Â/β) | supported=True | §8.1–8.2 (BC with a Gaussian averages), §10.5, §12.3, §12.5. | gap: Ch16 cites full 'Section 10.6' and 'Section 11.7' (section-map finding).
- Ch17: the head inventory for the strip recipe (freeze success, checkpoint and TTC; drop the keypoint head, the FAST-token query and the FM Q-like query) | supported=False | §11.5 has success, completion, garment, keypoints and the chunk head. | gap: The checkpoint probe, the TTC probe and the training-only FAST query are missing (major finding).
- Ch17: async is possible because weighted BC has no ratio to invalidate | supported=True | §12.4 (two loops; no ratio; stale data stays usable and fades at ×0.98), §12.5 table. | gap: The 'importance ratio' wording only (finding).
- Ch18: plain flow-matching BC (sample u, form the interpolant, regress velocity); 'four of the five heads are linear probes' off one query token | supported=True | §10.2 (six-line training step); §11.5 (query token of 2,048 numbers, one matrix per head). | gap: The word 'interpolant' never appears (finding).
- Ch18: keep the advantage token masked to neutral for the BC baseline; stochastic masking makes CFG available | supported=True | §13.5 ('none' is a real input seen in about 30% of draws), §13.6 (A<0 always neutral; A≥0 masked with P ramping 0.5→0.1). | gap: None.
- Appendix B E5: step-count (K) sweep and the nearest-sample quality metric | supported=True | §9.4 pitfall (sample 50 times at 10, 5 and 2 steps; tight clusters vs gap-filling), §10.4 comparison. | gap: EMA is absent and LeRobot's port lacks it (finding).
- Appendix B E6(b): the 783-token prefix and its three deliberate mismatches with a released π0 checkpoint | supported=False | §11.6 stage 1 gives the 783 count; the §11.6 rig box gives verified config names and lines. | gap: It does not mark the query, joint-bin, garment and advantage tokens as LeHome additions, or say that stock π0 puts state in the suffix (finding).
- Appendix B E7: about 30% condition dropout with a null token | supported=True | §13.5, §13.6, and the Ch13 words box ('Null token, condition dropout'). | gap: None.

######## BRIDGE TABLE
- observation (what the cameras and joints show now) || o, o_t (s for a fully observed state in Ch1–7) || o_t; Diffusion Policy O_t with T_o frames; π0 o_t = [images, prompt, q_t]; LeRobot batch keys observation.images.*, observation.state; n_obs_steps || Ch15–18; App B E5/E6
- a demo; an action || a, a_t; demonstrations drawn from π_β || a_t; LeRobot batch['action'] and actions in the flow code || Everywhere
- behavior data / the people who recorded the demos || π_β (behavior policy) || π_β, μ, 'logging policy' || Ch16 (DAgger, BC), off-policy papers
- chunk: 30 steps × 12 joint changes = 360 numbers || a_{t:t+H}, H = 30; d = 12 action dimensions (d is the model width in Ch11 and the done flag in Ch5–7) || π0 A_t = [a_t,…,a_{t+H−1}] with H = 50; Diffusion Policy T_p; LeRobot chunk_size (pi0/pi05 default 50), horizon (diffusion default 64) || Ch15 (inpainting, execution length), Ch17, Ch18
- execute the first 5 of 30, then call again || execution length n_e (Ch15) || Diffusion Policy T_a; LeRobot n_action_steps (pi05 default 50, diffusion 32); RTC execution_horizon || Ch15 §15.2, Stage D bandit knob
- best guess + wobble (center, spread) || μ_θ(s), σ_θ(s), diagonal Σ; Ch6 pre-squash ã = μ + σ⊙z || N(μ, σ²I); papers write u for the pre-tanh sample; torch Normal(...).rsample(); SB3 log_std || Ch16 (Gaussian BC), interviews
- the draw || z ~ N(0, I); a^0 = z || ε (diffusion), x_0 or x_1 in flow papers depending on direction; LeRobot noise from sample_noise() || Ch15 (noise temperature, best-of-N)
- noise temperature || T_z || LeHome report τ (0.7–0.9 per garment type) || Ch15 §15.6, Ch18 Stage D
- noise level k (higher = noisier) || k; N_diff training levels || DDPM t, x_t; diffusers timesteps; LeRobot num_train_timesteps = 100 || E5, Diffusion Policy paper
- signal share / noise share of the mix || √ᾱ_k, √(1−ᾱ_k); ᾱ_k = Π α_k, α_k = 1 − β_k; σ_k || alphas_cumprod, betas; LeRobot beta_schedule = 'squaredcos_cap_v2' || E5
- noisy action (the forward mix) || a_k = √ᾱ_k a + √(1−ᾱ_k) z || x_t (DDPM), A_t^k (Diffusion Policy); scheduler.add_noise() || E5
- noise guess || ε_θ (written ẑ) || ε_θ(x_t, t); prediction_type = 'epsilon'; 'denoiser' || E5, Ch15 CFG caveat
- (not named) uphill direction of the density of noisy actions || score ∇_a log p (full §9.5, Ch15 §15.4) || s_θ(x, t), score matching, score-based models; ε_θ = −σ_t × score || Ch15 CFG justification, interviews
- guess (the clean action implied by the noise guess) || â, x̂_0 || x0-prediction; LeRobot prediction_type = 'sample' || E5, Ch15 inpainting
- DDPM 're-mix with fresh noise' / DDIM 'no fresh noise, skip levels' || ancestral sampling; DDIM η = 0 || noise_scheduler_type = 'DDPM' / 'DDIM'; num_inference_steps (None means all 100) || E5
- flow time u (0 = draw, 1 = action) || u ∈ [0, 1], never the environment step t || π0 paper τ, action at τ = 1 as here; flow papers t; openpi/LeRobot time is reversed: 1 = noise, 0 = action, training time ~ Beta(1.5, 1)·0.999 + 0.001 || Ch15 (inpainting onset t_ip), Ch18 Stage B
- the point on the line || interpolant a^u = (1 − u)z + u a || x_t, ψ_t, A_t^τ; LeRobot x_t = time·noise + (1 − time)·actions || Ch18 ('form the interpolant')
- the line's arrow a − z || conditional target u(a^u | a) = a − z (CFM target) || conditional vector field u_t(x | x_1); LeRobot u_t = noise − actions (sign flipped by reversed time) || Ch18, code reading
- the arrow (network output) || velocity field v_θ(a^u, u, o) || v_θ, vector field; LeRobot v_t from denoise_step / action_out_proj; loss F.mse_loss(u_t, v_t) || Ch15 §15.3.3, Ch18
- (guess − point) ÷ (flow time left) || marginal velocity (E[a | a^u] − a^u)/(1 − u) || marginal vector field; RTC/inpainting guidance W_j(a_prev − a^u_j)/(1 − u); LeRobot policies/rtc (prefix_attention_schedule, max_guidance_weight) || Ch15 §15.3
- number of steps; step = 1 ÷ steps || K (integration steps), step 1/K || π0 δ = 0.1; NFE; LeRobot num_inference_steps = 10, euler_integrate with dt = −1/num_steps || Ch15 latency, E5 K sweep
- plausibility; needed draw || Gaussian posterior weights inside E[a | a^u] (no separate symbol) || posterior over clean samples; 'optimal denoiser' || Ch13/15 Bayes view
- log-probability (the bell's one-line score) || log π_θ(a | o) || log-likelihood; torch .log_prob(), absent on LeRobot diffusion/pi0 policies || Ch7 §7.5, Ch16, E5/E6 'why no log_prob'
- stretch (how much a step spreads draws apart) || divergence ∇·v_θ (trace of the Jacobian); change of variables || instantaneous change of variables (CNF/FFJORD); Hutchinson trace estimator || Ch7 §7.5, Ch16
- the ratio and its window 0.8–1.2 || ρ_t(θ) = π_θ/π_θold; clip 1 ± ε, ε = 0.2; L^CLIP || PPO paper r_t(θ), 'probability/importance ratio'; SB3 clip_range = 0.2, n_epochs = 10 || Ch17 §17.4.1 async argument
- advantage = outcome − usual outcome || A^π, Â_t; GAE δ_t, λ, γ || Â_t; LeHome Ã_t = w·Â^GAE + (1 − w)·Â^grp + Â^Φ with γ = 0.999, λ = 0.99 || Ch14, Ch18 layer three
- usual outcome (the success head's guess) || V(s); V̂_t = α(p̂_succ(s_t) − R_acc,t), α = 0.5 || LeHome V(s_t) = P(success | s_t) − R_t^cum, α_s = 0.5 'damped baseline' || Ch14 §14.4–14.5, Ch18
- success / completion / garment / keypoints heads (frame heads) || linear probes on the query token; λ_succ, λ_comp, λ_gar, λ_kp; completion C̄ as Φ = α_c·C̄ || LeHome 1×2048 query, weights 0.05/0.02/0.02/0.02, plus checkpoint 0.001, ttc 0.05, FAST 0.01 (not in gentle) || Ch14 (Φ), Ch17 freeze/drop, Ch18 layer one
- keypoint ratio = distance ÷ pass distance (21 checks) || d^(i), normalized keypoint distance || LeHome keypoint head and success checker || Ch14 checkpoint reward, Ch17 (dropped on hardware)
- chunk head; its target = outcome − success guess (held fixed) || Q-like / action-conditional head; Δ_succ = y − sg(p̂_succ); λ_Q,· || LeHome 'FM query' / wm_flow, success residual; sg(·) = .detach() || Ch15 §15.5 best-of-N, Ch17, Ch18
- weight e^(advantage ÷ temperature); temperature || w_i = exp(Â_i/β), β || AWR β; 'filtered BC' as β → 0; LeHome P(i) ∝ e^clip(Â, −2, 2) (β = 1, in the sampler) || Ch14, Ch16, Ch18 layer four
- tag: good / not good / none || c ∈ {+, −}, null token ∅, advantage condition c_A || π*0.6 text 'Advantage: positive/negative' (indicator I_t); LeHome learned advantage token in its own attention group plus an adaRMS vector || Ch15 CFG, Ch18 (mask to neutral)
- the cut (30th percentile) || ε_A || π*0.6 ε_ℓ (per task, computed on value predictions) || Ch14 (threshold as a nonlinear consumer)
- untagged loss + tagged loss || −log π(a|o) − η log π(a|o, c) || π*0.6 writes α for η; for flow, read each −log π as the FM loss; CFGRL || Ch15
- no-tag dropout on ~30% of draws; LeHome gating 0.5 → 0.1 || condition dropout; gating ramp || classifier-free training, p_uncond (10–20% in image papers); LeHome P(neutral) ramp || Ch15, Ch18, E7
- dial g || g; ṽ = v(∅) + g[v(c_A) − v(∅)] || π*0.6 β; LeHome α (7–9); Ho and Salimans w = g − 1; diffusers guidance_scale. Not RTC's max_guidance_weight, which is inpainting guidance. || Ch15 §15.4, Ch18 Stage D
- staleness ×0.98; outcome-only segment advantage || blend weight w; Â^grp (GRPO-style anchor) || LeHome A^seg, w = min(sampling share, 1); GRPO || Ch14 §14.6
- prefix / suffix / KV cache / query token / action expert || same words; attention Q, K, V, d_k || PaliGemma prefix + Gemma-300M expert; LeRobot paligemma_variant = 'gemma_2b', action_expert_variant = 'gemma_300m'; pi05 adarms_cond carries flow time; 783-token LeHome prefix vs stock π0 state token in the suffix || Ch17 inference server, App B E6(b)
- L_text + 10 × L_flow || L_NTP + α·L_FM, α = 10 (π0.5) || π0.5 paper α = 10; knowledge insulation (π*0.6) || Ch18 fine-tuning
- FAST tokens || FAST tokenizer (DCT + byte-pair encoding) || LeRobot pi0_fast; LeHome training-only FAST query || Ch17 strip recipe
- Section numbers: gentle §8.6, 9.5, 9.6, 10.5, 10.6, 11.6 || Field Guide §8.7, 9.6, 9.7, 10.6, 10.7, 11.6–11.7 (full map in the first finding) || — || Ch5, Ch7 and Ch16 cross-references, App B E6(b)