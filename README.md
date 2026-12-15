# rl — theory hub and learning roadmap

The central place for RL + robotics theory and planning. The experiments live in sibling repos; this repo holds the map.

## Contents

- **`ROADMAP.md`** — the 5–6 month robot-learning study roadmap: how the four fronts (RL, robotics, ROS 2, simulation) fit together, phased milestones, and the LeHome replication capstone.
- **`textbook/rl-field-guide.pdf`** — *Reinforcement Learning for Real Robots* (2nd edition). **295 pages, 18 chapters in 5 parts + 2 appendices**, covering the full LeHome Challenge stack and the HIL-SERL learner on the SO-101. Part I foundations (MDPs → policy gradients → PPO/GAE); Part II learning from data you already have (AWR/AWAC → off-policy actor-critic and TD3 → SAC → RLPD); **Part III the generative-policy arc** (why Gaussians fail → diffusion from zero → flow matching → VLAs → *PPO vs. VLA-RL side by side* → RECAP); Part IV reward/advantage engineering, inference-time optimization, DAgger/HIL-SERL, sim-to-real; Part V the staged replication capstone. Every key equation is followed by an "In plain words" box; every chapter has a jargon box, worked examples with all arithmetic shown, and an end-of-chapter checkpoint. Appendix A is a tiered reading guide; Appendix B is the experiment ladder (E1–E12, plus E4b and E4c for the off-policy chapters).
- **`textbook/rl-field-guide-part1-2-refresher.pdf`**, *PPO, SAC and Friends, Remembered* (Dec 2026): a 46-page gentle refresher of Chapters 1–7.
  - **What it holds:** one card per method, covering the intuition, the one equation, the knobs, your verified rover results, a tested "train it" snippet and a recall check.
  - **Shared example:** the book's own three-grasps toy, carried through PG, PPO, AWR, TD3 and SAC.
  - **Closing cards:** a side-by-side comparison, a library card (checked Dec 2026), a bridge into Part III with the roadmap gate questions, and a one-page cheat sheet.
  - **Bookmarks:** the PDF has them for iPad navigation.
  - **Sources** are in `textbook/refresher/`:
    - `REFRESHER.md` is the contract;
    - `notes/` holds the book extracts, verified rover facts, verified library facts and the snippets that ran;
    - `plans/` holds the toy numbers, figure scripts, and the audit with its rulings;
    - `check_refresher.py` is the checker.
  - **Build:** `cd textbook/build && python3 build_refresher.py` (one card: `--only r06`).
- **`textbook/rl-field-guide-part3-gentle.pdf`** — *Generative Policies, Gently* (Dec 2026): a 108-page companion rewrite of Part III (Chapters 8–13) for easier reading. It uses about 20–40 inline symbols per chapter instead of 136–317, at most 3 key equations, one running "mug" toy worked by hand in every chapter, and 6–8 figures per chapter. Derivations sit in optional boxes, and quick reminders re-teach the Chapter 1–7 ideas they need. The appendix "Bridge back to the full edition" maps its sections and notation onto the full edition, for Part IV onward. Sources are in `textbook/gentle/`: `GENTLE.md` is the style contract, `plans/` holds the chapter plans, the canonical toy numbers (`unified_numbers.py`), and the audit with its rulings, and `check_gentle.py` checks the budgets. Build with `cd textbook/build && python3 build_gentle.py` (one chapter: `--only ch09`).
- **`textbook/chapters-ed1/`** — the 59-page first edition's sources, kept for reference.
- **`textbook/research/`** — verified research digests (LeHome tech report, Pi0.5/Pi*0.6, auxiliary papers, off-policy actor-critic and SAC, RLPD, the HIL-SERL rig's learner) used to fact-check the book.
- **`textbook/chapters/`** — chapter sources (HTML fragments); **`textbook/frontmatter.html`** — cover/TOC/preface.
- **`textbook/STYLE.md`** — the house style contract (pedagogy rules, box types, figure palette, notation discipline). Read it before writing or revising any chapter; it is what makes the book readable.

## Rebuilding the PDF

```bash
cd textbook/build && python3 build.py     # assembles book.html, renders via headless Chrome
```

Requires `google-chrome`, `node` (for `build/render.js`, which drives Chrome over the DevTools protocol and prints only after Paged.js finishes pagination), and `poppler-utils`. MathJax, Paged.js, and `chrome-remote-interface` are vendored under `textbook/` — no network needed to rebuild.

## Sibling repos (the practice)

| Repo | What it is | Roadmap phase |
|---|---|---|
| `../rl-boarding` | Gymnasium fundamentals (gridworld, wrappers) | done — foundations |
| `../rl-rover` | Custom env → PPO → MuJoCo → domain randomization → real rover; v1 adds LIDAR + ROS 2 | Phases 0, 4 (ROS 2 track) |
| `../hil-serl` | HIL-SERL on the real SO-101 with LeRobot | Phases 1, 4 |
| `../lehome-replica` (future) | The capstone | Phases 2–4 |
