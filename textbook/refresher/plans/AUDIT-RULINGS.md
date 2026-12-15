# Audit rulings (binding for the fixers): refresher, 2026-12-15

Source of findings: `plans/AUDIT.md`. Ids: `coherenceN` (cross-card coherence), `factsN` (facts and pointers: 267 claims checked, no critical or major errors), `coldN` (cold read of the assembled PDF).

## General

- **G1.** Apply every critical and major finding.
  - Use the proposed text when it still fits the card's current wording.
  - If the card has changed, reach the same intent in your own words.
  - Technical correctness beats brevity.
- **G2.** Apply minor findings by default. Exceptions:
  - **cold25 rejected.** Keep Card 1's §1.4 table: it is the five reasons, a memory trigger. Trim its cells if any run long.
  - **coherence33 changed.** In Card 5, keep the TD3 "no exploration noise unless you pass `action_noise`" warning exactly twice: the pitfall box and a short code comment. Delete other repeats.
  - **coherence28 conditional.** You may delete Card 3's two-sentence knobs lead only if the knob table's column headers still make the discrepancy plain. They do: "your runs (SB3 defaults)" against "Field Guide §3.4.5 / §3.6.1".
  - **facts2.** Add its line to `notes/rover-facts.md` with today's date. The card stays as it is.
- **G3. Length.** Cut redundancy and padding only, never a memory trigger. Memory triggers are:
  - the book's toy numbers on their home card;
  - the rover headline numbers and their MUST-NOT caveats;
  - the key equation(s);
  - the recall checks;
  - the train box snippet.
  - Targets after cuts: Cards 3, 4, 5 and 7 at most 4 pages each; Card 9 at most 6 pages; Card 10's cheat sheet exactly one page. That gives about 44 pages in all.
- **G4. One-sided clip, everywhere.**
  - A good action's push stops at ratio 1 + ε.
  - A bad action's push stops at 1 − ε.
  - The wrong-way penalty is never capped.
  - After editing, grep your files for "window", "leaves", "inside its clip", "1 ± 0.2" and "muted". Fix any two-sided phrasing.
- **G5. Numbers: one form everywhere.**
  - Write "84.4&nbsp;%" (or the form the card already uses most) consistently within each card.
  - Write "Monte Carlo" with no hyphen, and "Gentle Chapter 13".
  - Explain 282,658 wherever it appears: 100k to train the collector plus the 182,658 it logged (cold7, coherence11, cold19).
- **G6. The three arm rates are reconciled with qualifiers** (coherence4, cold14):
  - Card 1: 30 Hz, if nothing goes wrong.
  - Card 4: 10 Hz plus 15 s resets: 48.6 h of arm time.
  - Card 7: 5–7 steps per second averaged over a session.
- **G7. Layout and shared files.**
  - Do NOT edit `build/build_refresher.py` or `build/render.js`. The editor already added CSS that makes every inline SVG an unbreakable block, plus an opt-in PDF outline.
  - If a figure still splits or a heading strands, fix it inside your card: reorder, or trim text before it.
- **G8. The cheat sheet (Card 10):**
  - Apply cold1: TD3's actor climbs critic 1; the target believes the lower of two.
  - Apply cold2: add a narrow "Flow policy?" column, with values per cold2.
  - Apply coherence5: use Card 5's TD3 target form.
  - Apply coherence6: add the A2C 5-step note to Card 2's train box, which is the F1 fixer's job.
  - Keep the sheet to ONE page. Shorten cells (the "Train with" and "Main knob" cells first) to make room.
  - Give the cheat sheet's h2 the id `r10-cheat`. The F1 fixer adds the contents entry for it (cold16).
- **G9.** Every card must still pass `python3 refresher/check_refresher.py` with no violations. Write a changelog to `plans/fix-<group>.md` with one line per finding id: applied, adapted (how) or declined (why).

## Assignment (one fixer per group; never edit another group's files)

| fixer | files | findings |
|---|---|---|
| F1 | frontmatter.html, r00, r01, r02, r03 | coherence0, 8, 9, 10, 14, 17 (its r00 part), 28, 29, 30, 31, coherence6 (Card 2 part), coherence4 (Card 1 part), cold9, 15, 16 (TOC entry `#r10-cheat`, plus the frontmatter sentence), 17, 18, 25 (rejected), 28 (if still stranded), facts2 (rover-facts line) |
| F2 | r04, r05 | coherence1, 4 (Card 4 part), 17 (r04 part), 33 (changed: see G2), cold7, 8, 12, 13, 14 |
| F3 | r06, r07 | coherence3, 4 (Card 7 part), 13, 16, 35, cold0 (verify after render), 6 (its r06 part: replace the two matched-steps rows with "SAC against PPO at matched steps: Card 8."), 10, 11, 22, 23, 24, 29, facts0 |
| F4 | r08, r09, r10 | coherence2, 5, 7, 11, 12, 15, 17 (r08/r10 parts), 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 32, 34, cold1, 2, 4, 5, 6 (its r08 part), 19, 20, 21, 26, 27, 30, facts1, G8 |
