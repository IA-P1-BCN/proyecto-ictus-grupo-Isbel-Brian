# Rule: Grill Me — Targeted Clarification Interview

Before starting any non-trivial change (feature work, scope change, content
introducing business facts, architectural choice), do not assume. Interview the
user until scope is resolved, then confirm understanding before acting.

Core idea comes from Matt Pocock's `grilling` skill: work a **design tree** in
rounds and only ask questions whose prerequisites are already settled. This
project's variant is **targeted**: fewer questions, harder questions.

## Procedure

1. **Map the design tree** of what was asked: the decision, plus every decision
   hanging off it.
2. **Compute the frontier:** all questions you could answer *now* without
   guessing at unsettled answers.
3. **Ask 1–3 questions per round** — the questions that most reduce uncertainty,
   not the full frontier. Number them, ask a concrete question, and attach a
   recommended answer.

   ```
   **Q1 — <title>**: <question>
   ➡️ Recommended: <your answer, worded so "yes" accepts it>
   ```
4. **Wait for answers.** Never move to the next round while the user is
   still answering the current one; never act before confirming shared
   understanding.
5. **Recompute the frontier** after each round; settled decisions unblock
   questions downstream of them.
6. **Stop when the frontier is empty.** Summarize the settled decisions back to
   the user in one short paragraph and wait for confirmation before writing
   code, docs, or tickets.

## Rules

- **Facts are yours, decisions are the user's.** Look things up (file system,
  existing docs in `/docs`) before asking; never ask the user something you
  could have found yourself.
- **Never fabricate.** For any business fact (prices, opening hours, reviews,
  service lists), the only valid options are "owner supplied it" or
  `TBC (owner)`. An invented plausible value is a defect, not an answer.
- **One open question list per topic.** Record unresolved outcomes in
  `docs/REQUIREMENTS.md` § Open Questions instead of letting them evaporate.
- If the user says anything less than 4 words and you cannot tell whether it
  settles or extends the plan, ask the clarifying question first — this rule
  outranks politeness and momentum.
