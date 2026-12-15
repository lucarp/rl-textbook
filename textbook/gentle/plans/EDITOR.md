# Editor's rulings for drafting (binding, highest priority)

If any of these files conflict, the earlier one in this order wins:

1. this file;
2. `UNIFIED.md`;
3. `../GENTLE.md`;
4. your chapter plan `chNN.md`.

The plans are excellent. These rulings exist to guard against the one new danger they create.

**E1. Do not trade symbol density for number density.** The reader's complaint was density. A
ledger of four-decimal numbers is just as dense as a page of symbols. The toy must read like a
story with a few numbers in it, not like a spreadsheet.
- In a prose sentence, use **at most 3 numbers**.
- Use **2 decimals in prose**. Use 3 only when the text points at the difference the third decimal
  makes.
- Four-decimal values live **only** inside `<pre class="calc">` blocks or tables.
- Keep each calc block to about 12 lines. Introduce it with one sentence on what to look for, and
  follow it with one sentence on what it showed.
- A number that supports no point the text makes is cut, even if the plan lists it.
- **Every number you do print must equal UNIFIED.md's value** (or your plan's, where UNIFIED.md is
  silent), correctly rounded.

**E2. Box cap.**
- At most **14 boxes per chapter** (the `.key-eq` divs do not count); 10–12 is ideal.
- Word limits: a box ≤ 120 words; `deeper` ≤ 150; the papers-and-code box ≤ 180; the checkpoint
  ≤ 150.
- Boxes interrupt the main line. When a box's content is essential, it belongs in the main line.

**E3. The core intuitions are protected.** If the budgets force cuts, cut in this order:
- secondary numbers;
- second examples;
- extra boxes;
- side remarks.

Never cut the teaching steps of a core intuition (words, then picture, then numbers). Under-writing
a core intuition is still the defect this whole edition is built to avoid.

**E4. Voice.**
- Warm, direct, "you". Name a difficulty honestly when there is one. No cheerleading, no hype.
- Mention the "gentle edition" at most once per chapter, in the opening if at all.
- Use American English.

**E5. Different settings.** Where an example setting differs from the full field guide, say plainly
once which setting this edition uses and why. Example: this edition uses SB3's default of 10 PPO
epochs, which is your rover's setting, while Field Guide §10.6 uses 4.

**E6. Figures.**
- Compute every plotted coordinate with Python from the toy numbers.
- SVG text is never smaller than 10, never overlaps a line or another label, and stays inside the
  viewBox, legends included.
- Then look at the rendered page and fix what you see.

**E7. Headings.**
- The opening section is an `<h2>` titled exactly "The chapter in one page", unnumbered and placed
  first. It ends with its own takeaway.
- After it, number the sections N.1, N.2, ….

**E8. Markup.**
- No `style="…"` attributes on HTML elements. SVG presentation attributes are fine.
- Every `<figure>` has a `<figcaption>` starting "Figure N.k —".

**E9. "Go deeper"** names the matching Field Guide sections and at most two papers.
