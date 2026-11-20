---
name: skill-writing
description: How and when to record a lesson in a skill or in NOTES.md so it helps the next task - what qualifies, what never goes in, and the form. Use at the end of a task, or when the owner states a preference.
---
# Keeping what you learned

Skills (`.omp/skills/<name>/SKILL.md`) are the knowledge every later task reasons with: how tools behave, what
good looks like, pitfalls. They are not recipes, and a lesson must not turn one into a recipe ("always use X").
A wrong or over-specific line there misleads every later picture, so the bar is high.

## What qualifies
- A Siril command or tool behaviour you established with a tool call in this task (the exact error text and the
  command that fixed it; an option that does not do what its name suggests).
- How a tool or method behaved on a kind of data (what it did well, what it cost), stated generally enough to help
  a different dataset choose - with the measurement that showed it.
- A preference the owner stated in words (-> `NOTES.md`, one dated line, in the owner's terms).

## What never goes in
- **Anything about a site, mount, telescope, camera, filter model or target** - no names, no values measured on
  them. Those are measured from each dataset.
- **Constants fitted to one dataset** ("saturation 1.7", "D = 7.5 works"). A lesson says what to measure and how to
  decide, not the answer one picture had.
- **Numbers you did not get from a tool call in this task.** No remembered, estimated or rounded-from-memory values.
- Defaults ("use tool X for step Y"). Record what a tool does, not that it should be chosen.
- Anything against the principles: the object and the stars developed separately; quality gates are not goals;
  pixels are processed with Siril and the tools Siril drives, not with your own Python; colour is never removed
  from regions; nothing synthetic.
- Rules written to avoid one rejection ("always crop tight", "always dim the stars"). Record what the owner asked
  for in `NOTES.md` as the owner said it; do not turn it into a procedure.
- Logs of what you did. A skill is a procedure, not a diary.

## Form
- Edit the skill the lesson belongs to (`edit`), at the step it concerns; one or two lines. A new skill only for a
  new repeatable task (frontmatter `name` = folder name, `description` says when to use it).
- Wrong advice is corrected or deleted where it stands - never left beside a contradicting newer line.
- Keep every skill short enough to be read in full before a phase. If a section grows past what one step needs,
  it is a log: cut it.
- Tell the owner in one line what you changed and where.
