---
name: processing-workflow
description: The map of the craft - what turning raw subs into a finished astrophotograph involves, stage by stage - what each stage is for, what to examine before deciding anything, the decisions that are yours and what they depend on, what the stage must hand on, and which skill holds the knowledge for it. Not a recipe. Read first on every processing task.
---
# From raw subs to a finished picture: the craft

This is a map, not a route. It tells you what has to be achieved and what you have to decide; it does not tell you
which tool or value to use - that comes from looking at this dataset and reasoning (the six questions in your
system prompt: what is the step for, what does the data say, what can do it, which suits this data and why, compare,
move on). Two datasets rarely want the same chain.

## What is fixed, and what is yours

**Fixed by physics / the tools** (not choices):
- Calibrate, then register, then stack. Darks must match exposure and gain; flats must match filter and optical
  train and have their bias removed.
- Photometric work happens on **linear** data: gradient modelling, plate solving and colour calibration,
  deconvolution. Colour calibration needs the plate solution.
- A stretch whose curve starts at zero needs the sky pedestal removed first.
- The object and the stars can only be developed differently if they are separated first.
- Every pixel of the picture comes from the data.

**Yours** (decide per dataset, by evidence): which subs to keep; rejection and weighting; drizzle or demosaic and at
what scale; whether there is a gradient to remove and with which model; whether and how to deconvolve; how much
noise reduction, where in the chain, with what; whether to separate the stars and with what; which stretch (there
are many) and how far; how to build contrast and colour; how to treat the stars; the palette for narrowband data;
the crop. Optional steps are optional: a step that does not improve this picture is left out.

## The stages

Each entry: the purpose, what to look at first, the decisions, what it must hand on. Knowledge for it: the skill named.

### Know the data and the object  (`data-formats`, `reference-imagery`)
- `status`, `inspect_dataset`: camera, Bayer pattern or mono, filter, sampling (arcsec/px), exposure groups, nights,
  calibration frames, pointing spread. Look at a few subs of every night.
- `object_info` and **a well-made published picture of the object**: what it is, how large in your frame, its
  structure, colours, dynamic range (bright core? faint outskirts?), how rich the star field is. This sets what the
  picture should become and is what your result will be judged beside.
- From these, form a view of the job: what will be hard here (faint signal? huge dynamic range? dense stars?
  undersampling? gradients? few subs?) - that is where your attention goes.
- Write the plan (`todo`) as the decisions you expect to make, plus everything the user asked for by name.

### Preprocess: subs -> a linear stack  (`siril-commands`)
- Purpose: the cleanest, sharpest, deepest linear stack the subs allow, with true flat-fielding.
- Look first: per-sub measurements after registration (`sequence_report`): seeing, trailing, clouds, sky
  brightness, rotation, dither.
- Decisions: which subs to drop (and why); weighting; rejection method and limits; Bayer drizzle or demosaic;
  scale and pixel fraction; per-sub corrections the data calls for (banding, changing gradients).
- Hands on: a stack with round single stars across the field, no trails or hot-pixel streaks, no banding, edges
  that show where coverage ends. Faults seen here are fixed here.

### Restore: stack -> the best linear image  (`siril-commands`, `external-tools`, `narrowband-color`)
- Purpose: remove what is not sky (uneven borders, gradients, colour bias, optical and atmospheric blur, noise)
  without removing or inventing anything that is.
- Look first: `view_image stretch=stf`, `background_map`, `star_analysis`, `image_stats`; the survey cut of the
  same field for what is real.
- Decisions: the crop of the uneven borders; whether a gradient exists and which model fits it; sensor and filter
  for colour calibration; deconvolution - whether the data supports it (sampling, S/N), which method, how strong;
  linear noise reduction - whether, how much.
- Hands on: a linear image with a flat neutral sky, the object's faint outskirts intact, stars tighter with no
  rings and their light conserved, noise lower with real grain left.

### Separate the stars  (`external-tools`)
- Purpose: let the object and the stars be developed for what each is.
- Decision: which remover leaves the object untouched on this field; on some pictures (star clusters, sparse
  fields with a bright compact object) whether to separate at all.
- Hands on: a starless image with no holes or smears, and the stars on black.

### Develop: linear -> the picture  (`stretching-finishing`, `narrowband-color`)
- Purpose: show everything the data holds, beautifully: depth from faint outskirts to bright core, real contrast
  and colour, stars that serve the object, a dark quiet sky.
- This is where most of the picture is made and where most of your exploration belongs: candidate stretches side
  by side, how far to take contrast and colour, how prominent the stars should be.
- Hands on: the picture.

### Compose and judge  (`image-assessment`)
- Crop for the object; choose the orientation (quarter turns to the way the object is usually shown, or as shot:
  `reference-imagery`, Orientation); then judge as a critic beside the published picture; fix the weakest thing;
  repeat until what remains is limited by the data.

### Deliver
`save_output path=<final> name=<object> final=true`, then `finish_task`: the chain you chose **and why at each
decision**, what each night contributed, what limits the picture, what more data would buy. Then delete the large
intermediates; keep the scripts, the stack and the linear, starless, star and final images.

## Spending the effort well

- Explore where it changes the picture; decide quickly where it does not.
- Try slow things on a representative 1:1 crop first (a piece of the object, some sky, some stars), then run the
  chosen one on the full frame.
- Compare candidates side by side on the same region (`compare_images`) - memory of how the last one looked is
  not a comparison.
- Get a complete picture early, even a rough one. Its weakest point tells you where the next hour should go.
- One line of reasoning per decision in your messages: what you saw, what you tried, what you chose and why.
- A direction that has not helped after an honest try is dropped. Never stack fixes on a result that is wrong at
  an earlier step: go back to that step.

## What the user asks for by name

A tool or method the user names is used, at the place in the chain where it belongs. If it makes the picture worse,
deliver with it as asked and show the comparison - the user decides. "Sharpest / most accurate restoration" means
the restoration decisions made on evidence and checked (stars tighter, light conserved, nothing invented).
"Stunning" means the development done with ambition and judged honestly - depth, contrast and colour, never
brightness pushed until the highlights blow out.

## When something fails

- A Siril command fails: read the error line, then that command's entry in `reference/siril-commands-1.4.md` and
  the facts in `siril-commands`. Fix that line; do not re-derive the command by trial and error.
- A tool is not licensed or not installed: say so and choose among what is available.
- A job notice for a step you already replaced or abandoned needs no action: say so in one line and continue.
- The server restarted: the Siril session is gone, your files are not. `load` the last saved file and continue.
