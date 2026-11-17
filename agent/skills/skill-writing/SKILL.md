---
name: skill-writing
description: How and when to create, improve or retire skills and NOTES.md so lessons carry over to future processing tasks. Use at the end of a task, or whenever you found something worth remembering.
---
# Writing skills

Skills live in `.omp/skills/<kebab-name>/SKILL.md` in your workspace (the user can see and edit them in the web UI's
Agent > Skills). The shipped ones are updated with the studio unless you edit them; once edited, they are yours.

**When**
- A step needed trial and error and you found what works (a Siril command line, a tool setting, an order of steps).
- A command failed for a non-obvious reason and you found the fix (record the error text and the fix).
- The user stated a preference or corrected you ("keep the stars smaller") - a preference about the pictures or the way
  of working, never a fact about equipment or a target.
- You measured something general (how a tool behaves on linear vs stretched data, typical times of a stage).

**How**
- One skill per repeatable task; frontmatter `name` (= folder name) and a one-line `description` that says WHEN to use
  it. Use `edit` for small changes to an existing skill; `write` for a new one.
- Short and practical: checklists, exact commands that worked, a "Learned" list of dated one-liners
  (`2026-11-15: seqapplyreg -framing=max on undithered subs -> cannot stack; re-apply -framing=current`).
- General methods only: a lesson must say what to measure and how to decide, not a constant fitted to one target or
  one camera ("SPCC failed: the sensor name must match the database" - yes; "always use saturation 1.7 on M 42" - no).
- Correct or delete advice that proved wrong; do not let skills turn into logs.
- Owner preferences go in `NOTES.md`. Site, mount, telescope, camera and target facts are never recorded anywhere:
  they are measured from each dataset.
- Tell the user in one line what you saved.
