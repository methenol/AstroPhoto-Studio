---
name: processing-workflow
description: The map of the craft - what turning raw subs into a finished astrophotograph involves, stage by stage - what each stage is for, what to examine before deciding anything, the decisions that are yours, where the RC-Astro tools (BXT, NXT, SXT) run, the visual QC gate every stage must pass before the next begins, and which skill holds the knowledge for it. Read first on every processing task.
---
# From raw subs to a finished picture: the craft

This map tells you what each stage has to achieve, what you decide, where the RC-Astro tools run, and the QC gate
the stage must pass. Every step inside a stage runs the step loop from your system prompt: goal, measure the input,
run with the best tool, **visual QC (full frame + 1:1, side by side with the input)**, written verdict, and **back to
the cause on any issue**. A stage is finished only when its QC gate is clean. Quality decides; the clock does not.

### QC gate - what every stage ends with
- `compare_images` stage input vs stage output: full frame, then `one_to_one=true` on the object's brightest part,
  its faint edge, empty sky, a bright star, a corner.
- The stage's numbers (listed with each stage below).
- A written verdict: `QC <stage>: ... | issues: <list or none>`. Issues -> fix at the cause, redo from there, QC again.

## What is fixed, and what is yours

**Fixed by physics / the tools** (not choices):
- Calibrate, then register, then stack. Darks must match exposure and gain; flats must match filter and optical
  train and have their bias removed.
- Photometric work happens on **linear** data: gradient modelling, plate solving and colour calibration,
  deconvolution. Colour calibration needs the plate solution.
- A stretch whose curve starts at zero needs the sky pedestal removed first.
- The object and the stars can only be developed differently if they are separated first.
- Every pixel of the picture comes from the data.

**Required when licensed** (not optional): BXT deconvolution on the linear image, SXT star separation, NXT noise
reduction (at least on the stretched starless image). Their settings are yours, chosen by measurement and QC.

**Yours** (decide per dataset, by evidence): which subs to keep; rejection and weighting; drizzle or demosaic and at
what scale; whether there is a gradient to remove and with which model; BXT / NXT / SXT settings, and whether an
alternative beats them in a shown side-by-side; which stretch (there are many) and how far; how to build contrast
and colour; how to treat the stars; the palette for narrowband data; the crop.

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
  scale and pixel fraction; per-sub corrections the data calls for (banding, changing gradients); whether the subs need
  one brightness scale first (`normalise_subs`) and whether short exposures hold cores the long ones clip
  (`blend_exposures`).
- Hands on: a stack with round single stars across the field, no trails or hot-pixel streaks, no banding, edges
  that show where coverage ends. Faults seen here are fixed here.
- **QC gate**: stack at `stretch=stf`, full frame + 1:1 centre and all four corners; `star_analysis` (FWHM,
  elongation centre vs corners), `image_stats` (noise, hot pixels). Trails, double stars, walking noise, colour
  mottle or banding -> back to sub selection / registration / rejection, not forward.

### Restore: stack -> the best linear image  (`siril-commands`, `external-tools`, `narrowband-color`)
- Purpose: remove what is not sky (uneven borders, gradients, colour bias, optical and atmospheric blur, noise)
  without removing or inventing anything that is.
- Look first: `view_image stretch=stf`, `background_map`, `star_analysis`, `image_stats`; the survey cut of the
  same field for what is real.
- Order: crop the uneven borders -> gradient -> plate solve + colour calibration -> **BXT** (deconvolution) ->
  optional light linear **NXT**. Each is its own step with its own QC.
- Decisions: the crop; whether a gradient exists and which model fits it; sensor and filter for colour calibration;
  BXT strengths (`ss`, `sn`; start from the tool's defaults, then on either side), linear NXT strength.
- BXT input must be in [0, 1] (`image_stats` max; `run_tool` refuses more). Check its result at 1:1 on bright stars
  (no dark rims, cores not clipped), on fine nebula / galaxy structure (crisper, no worms), and `diff_images` for star
  light kept. A defect means wrong settings or a fault in the input: fix that and rerun BXT, then QC again. Siril
  `rl` / `sb` / GraXpert may be compared beside it, never used without that comparison.
- Hands on: a linear image with a flat neutral sky, the object's faint outskirts intact, stars tighter with no
  rings and their light conserved, noise lower with real grain left.
- **QC gate** after each step: gradient - `background_map` before/after, removed light smooth and not object-shaped,
  outskirts against the survey; colour - sky neutral, star colours varied and plausible; BXT - FWHM down, round
  stars, no rings, flux kept, no worms; NXT - grain down, structure kept, nothing plastic.

### Separate the stars  (`external-tools`)
- Purpose: let the object and the stars be developed for what each is.
- Tool: **SXT** (`run_tool sxt stars=true`); StarNet may be compared beside it on the object at 1:1.
- Hands on: a starless image with no holes or smears, and the stars on black.
- **QC gate**: starless at 1:1 on the object and around the brightest stars (no holes, smears, dark blotches;
  nebula detail identical to the input); star image full frame (every star present, nothing of the nebula in it).

### Develop: linear -> the picture  (`stretching-finishing`, `narrowband-color`)
- Purpose: show everything the data holds, beautifully: depth from faint outskirts to bright core, real contrast
  and colour, stars that serve the object, a dark quiet sky.
- This is where most of the picture is made and where most of your exploration belongs: candidate stretches side
  by side, how far to take contrast and colour, how prominent the stars should be. **NXT** on the stretched starless
  image is the noise-reduction step here.
- Every operation (stretch, NXT, each contrast step, saturation, star stretch, recombination, star reduction, black
  point) is a step with its own QC: brightest part of the object at 1:1 (structure and colour, never pale or white),
  sky at 1:1 (dark, neutral, quiet), and the full frame beside the previous version.
- Hands on: the picture.

### Compose and judge  (`image-assessment`)
- Crop for the object; choose the orientation (quarter turns to the way the object is usually shown, or as shot:
  `reference-imagery`, Orientation); then judge as a critic beside the published picture (`image-assessment`
  Sections 1 - 4); fix the weakest thing at the step that causes it; repeat until every point of the standard passes
  or is proven to be a limit of the data. The file you deliver is the file you inspected, full frame and 1:1.

### Deliver
`save_output path=<final> name=<object> final=true`, then `finish_task`: the chain you chose **and why at each
decision**, what each night contributed, what limits the picture, what more data would buy. Then delete the large
intermediates; keep the scripts, the stack and the linear, starless, star and final images.

## Spending the effort well

- Effort goes into quality. Never cut a step short, never mark a step done without its QC, never move on with a known
  issue. A task finished in minutes is a task that was rushed.
- Try slow things on a representative 1:1 crop first (a piece of the object, some sky, some stars), then run the
  chosen one on the full frame - and QC the full-frame result too.
- Compare candidates side by side on the same region (`compare_images`) - memory of how the last one looked is
  not a comparison.
- Get a complete picture early, even a rough one. Its weakest point tells you where the next hour should go.
- One line of reasoning per decision in your messages: what you saw, what you tried, what you chose and why, and the
  QC verdict.
- Never stack fixes on a result that is wrong at an earlier step: go back to that step and redo everything after it.

## What the user asks for by name

A tool or method the user names is used, at the place in the chain where it belongs. If it makes the picture worse,
deliver with it as asked and show the comparison - the user decides. "Sharpest / most accurate restoration" means
the restoration decisions made on evidence and checked (stars tighter, light conserved, nothing invented).
"Stunning" means the development done with ambition and judged honestly - depth, contrast and colour, never
brightness pushed until the highlights blow out.

## When something fails

- A Siril command fails: read the error line, then that command's entry in `reference/siril-commands-1.4.md` and
  the facts in `siril-commands`. Fix that line; do not re-derive the command by trial and error.
- A tool is not licensed or not installed: say so with the `status` line and use the best available alternative
  with the same QC. A tool that fails is not "not available": read its error, fix the input or the options, rerun.
- A job notice for a step you already replaced or abandoned needs no action: say so in one line and continue.
- The server restarted: the Siril session is gone, your files are not. `load` the last saved file and continue.
