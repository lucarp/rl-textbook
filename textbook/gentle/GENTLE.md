# The gentle edition of Part III — style contract

*Generative policies, gently* is a companion rewrite of Part III of *Reinforcement Learning for
Real Robots* (field-guide Chapters 8–13: why Gaussians fail, diffusion, flow matching, VLAs, PPO vs.
VLA-RL, RECAP). The full chapters in `textbook/chapters/` stay untouched as the reference edition.
This edition exists because Lucas finished Part I–II (PPO, SAC) and said: **"Too much math, too
dense and difficult to read… simplify, make it easier to read, but keep the math intuition."**

`textbook/STYLE.md` still applies (problem-first ordering, plain-words boxes, analogies with limits,
worked examples with every step, checkpoints, no compression, facts traced to `textbook/research/`).
Where this file conflicts with STYLE.md, **this file wins**.

## What went wrong in the full edition (measured, not guessed)

| Chapter (full edition) | prose words | inline TeX | display TeX | inline TeX per 100 words |
|---|---|---|---|---|
| 6 SAC (he found it hard) | 16.4k | 672 | 40 | 4.1 |
| 9 diffusion | 8.3k | 317 | 22 | 3.8 |
| 10 flow matching | 6.1k | 227 | 17 | 3.7 |
| 8 why Gaussians fail | 7.1k | 136 | 12 | 1.9 |

The pages are not too long. They are **symbol-saturated**: a symbol every 25 words, and side-roads
in nearly every paragraph (an alternative variance choice, a citation, a hyperparameter, a
historical note). Each one is small. Together they make every paragraph a re-read.

## The reader

The same reader as STYLE.md, now one step further on. He has read Chapters 1–7 of the full edition:
Gaussian policies, log-probabilities, PPO's ratio and clip, AWR's exponential weights, SAC. He
**understood them only with effort** and will not remember their formulas. He has never touched
generative models, transformers or VLAs. Density is his enemy, not difficulty. He wants to come
out able to *explain why each method works*, not only what it does.

## The ten rules

1. **Story, picture, numbers, and only then the symbol.** Every idea is first told in words, then
   shown in a figure, then run on the mug toy's numbers. An equation may appear only after that, as
   a compact summary of something the reader already understands. Never lead with an equation.

2. **Symbol budget.** Name things in words: "the noisy action", "the noise level", "the
   denoiser's guess". Use a symbol only inside a key equation or a calculation.
   - Each chapter introduces **at most 6 new symbols**, listed in its opening "symbols in this
     chapter" line.
   - **Inline TeX: target ≤ 60 per chapter, hard cap 90.** The full Chapter 9 has 317.
   - Plain numbers are plain text (0.494), never TeX.
   - No sub-subscripts, no decorations stacked three deep.

3. **Equation budget.**
   - **At most 3 key equations per chapter** (`<div class="key-eq">`).
   - **At most 8 display equations in total.** Calculations go in `<pre class="calc">` blocks or
     tables, not in TeX displays.
   - A key equation should label its own parts with `\underbrace{...}_{\text{plain words}}`, as
     long as it stays under ~600 px wide.
   - Each key equation is followed by a **"Reading it aloud"** box (`box plain`). The box
     translates the equation term by term and then plugs the mug toy's numbers in.
   - `\color` is **not available** offline in the vendored MathJax. Do not use it.

4. **No derivations in the main line.** Where the full edition derives something, give the *reason*
   as a picture, an analogy or a one-number check.
   - If a derivation is genuinely illuminating, it may go in **one optional box per section** (`box
     deeper`, titled "If you want the why", ≤ 150 words). Name the field-guide section that has
     the full version ("Field Guide §9.3.2").
   - The main text must read completely without these boxes. A reader who skips every one of them
     still understands the chapter.
   - Any algebra that *is* shown gets one move per line. Never hide moves behind "⟹",
     "rearranging gives" or "solving gives".

5. **One running toy for the whole part: the mug.** Its canonical numbers are below and are binding.
   Every chapter uses the toy at least once, in its main line, not only in a box. When a chapter
   needs a different toy (attention in Chapter 11, for example), keep it equally small and say why
   the mug does not fit there.

6. **Pictures carry the load.**
   - **At least 5 SVG figures per chapter.** One of them is a "whole chapter on one page" map, in
     the first section.
   - Captions teach: 2–3 sentences on what to notice.
   - A figure that replaces a paragraph of symbols is the most valuable thing in this edition.

7. **Short everything.**
   - Paragraphs of 2–4 sentences.
   - Sentences of 25 words or fewer, as a habit.
   - One idea per paragraph.
   - Every `<h2>` section ends with a one-line takeaway: `<p class="takeaway">…</p>`.

8. **Cut the side-roads.** Move these out of the main line: citations, hyperparameter values,
   alternative variants, history, implementation trivia, and "papers also call this…" notes.
   - Each chapter has **one** end-of-chapter box, "When you open the papers and the code"
     (`box jargon`). Side-road vocabulary goes there.
   - Anything that does not serve the chapter's 3–5 core intuitions is dropped. The full edition
     keeps it.
   - Names of methods and models (DDPM, DDIM, π0.5, RECAP) stay in the main line. They are what he
     will search for.

9. **Remind, never assume.** When an idea from Chapters 1–7 is needed (log-probability, PPO's
   ratio, an advantage, AWR's weights, SAC's entropy term), re-teach it in 2–4 plain sentences,
   in a `box reminder` titled "Quick reminder", at the point of use. He found those chapters hard.
   Assume he remembers the *names*, not the math.

10. **Keep the math intuition.** This edition is not a summary or an executive overview. Each
    chapter has 3–5 **core intuitions**, listed in the chapter plan. The reader must leave able to
    explain each one *in his own words, with the mug as the example*. Example: why the average of
    two good answers is a bad answer; why "guess the noise" is enough to generate; why crossing
    straight lines still carry noise to data; why a flow policy has no cheap log-probability; why
    asking for "good" actions works. These intuitions are the payload. Everything else serves
    them.

## Structure of every chapter

1. `<h1>` "Chapter N — title". Use the same chapter numbers as the full edition (8–13).
2. An opening section, "**The chapter in one page**":
   - five or six short sentences: the problem, the idea, why it works, what it costs;
   - the map figure;
   - a one-line list of the symbols this chapter will use, each named in words.
3. Four to six `<h2>` sections, numbered N.1, N.2, …. Use `<h3>` (N.1.1) only where a section
   genuinely has parts.
4. Somewhere in the main line, the mug toy, worked **by hand, every arithmetic step shown**.
5. Boxes:
   - at least one `lehome`, with facts traced to the research digests;
   - at least one `rig`;
   - at least one `pitfall`;
   - "Quick reminder" boxes where needed;
   - optional `deeper` boxes;
   - one "Words you will hear" `jargon` box mid-chapter, at the point the vocabulary appears.
6. End:
   - the **Checkpoint** box (4–6 bullets, each pointing back to a section);
   - the "**When you open the papers and the code**" box;
   - a two-line "**Go deeper**" paragraph naming the matching field-guide sections and at most two
     papers.

## Length

4,500–6,500 prose words per chapter. This edition is **lighter, not shorter**. The words saved by
cutting side-roads are spent on pictures, toy numbers and slower explanations of the core
intuitions. Under-writing the core intuitions is still the failure to guard against.

## The mug toy (binding canonical numbers)

Its source is field-guide Section 8.2.3. Every chapter uses these exact values.

- **Action:** one number *a*, the arm's approach angle around a mug. *a* = −1 means swing left,
  *a* = +1 means swing right, and *a* = 0 is straight at the mug.
- **The mug body:** the band from −0.6 to +0.6. Any action inside it collides.
- **Six demonstrations,** all for the same observation: **left swings −1.2, −1.0, −0.8; right
  swings +0.8, +1.0, +1.2**.
- **Best single Gaussian fit:**
  - mean 0.0, which is straight into the mug;
  - standard deviation 1.0132 (variance 6.16/6 = 1.0267);
  - **44.6% of its samples land in the mug** (2 × 0.7231 − 1 = 0.4462).
- **Derived quantities** (the denoiser's guess at a given noise level, a velocity, a weight, an
  advantage) must be **computed with Python and checked**. Show them to 2–3 decimals. If a chapter
  invents extra numbers for the toy (rewards and advantages in Chapters 12–13, for instance), it
  states them once as assumptions. The unifying spec fixes them so that all chapters agree.

## HTML mechanics (unchanged from STYLE.md unless stated)

- Each file is an HTML fragment: one `<section class="chapter" id="gchNN">`, with no
  `<style>` or `<script>`.
- MathJax `\(...\)` and `\[...\]`. Write `\lt`/`\gt`, never raw `<` or `>` inside TeX. No Unicode
  math glyphs inside TeX.
- SVG figures follow STYLE.md's palette and size rules: viewBox width ≤ 700, `font-family="Noto
  Sans"`, sizes 10–13.
  - **Every id is prefixed `gNNf<fig>`** (for example `g09f2arr`), so ids are unique across the
    whole edition.
  - Leave room for text: about 7 px per character at size 12.
- Boxes: `<div class="box plain|jargon|lehome|rig|pitfall|checkpoint|reminder|deeper">` with
  `<div class="box-title">…</div>` as their first child.
- Calculations: `<pre class="calc">`. Code (rarely needed here): `<pre class="code">`.
- Takeaways: `<p class="takeaway">`.
- Write references to the full edition as "Field Guide §9.3.2" and references inside this edition
  as "Section 9.3". Chapters 1–7 exist only in the full edition, so call them "Chapter 4 (AWR)" and
  so on.
- Build: `python3 textbook/build/build_gentle.py` writes `textbook/rl-field-guide-part3-gentle.pdf`.
  To render one chapter, run `build_gentle.py --only ch09`.
