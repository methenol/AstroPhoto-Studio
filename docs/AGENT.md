# The processing agent

An Oh My Pi (`omp`) agent with vision that processes a dataset end to end inside the container by operating Siril CLI
itself (a live siril-cli session per task, and one-shot Siril scripts), the external tools (GraXpert, StarNet2, RC-Astro, Cosmic Clarity), looks at
and measures every result, compares with reference imagery, and iterates until the picture passes its checks.

## Set up

1. Build the image as usual (`docker compose up -d --build`). The standalone `omp` binary of the pinned release
   (`OMP_VERSION` build arg, default 18.13.3) is installed at `/usr/local/bin/omp`. `AGENT=off` builds without it.
2. Open the **Agent** tab → **Settings**: switch it on, set the endpoint (`http://host:port/v1`), the model id, the API key
   (stored server-side in `OUTPUT_DIR/agent/settings.json`, mode 600; the UI only shows its last four characters),
   reasoning effort, thinking format (`auto`: `qwen` for Qwen models served by vLLM), context window and max output
   tokens, and whether the model takes images. **Test connection** lists the endpoint's models and asks the model what
   colour a test disc is (vision check).
   The same values can be given as first defaults in `.env` (`LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`,
   `REASONING_EFFORT`, `LLM_CONTEXT_WINDOW`, `LLM_MAX_TOKENS`, `LLM_THINKING_FORMAT`, `LLM_VISION`); settings saved in the
   UI win. `AGENT_ENABLED=false` switches the agent off for good.

## Use

- **✦ Process with the agent** (sidebar, on the open dataset) or **+ New task**: dataset, goal / guidance, optionally
  *unattended* (it never stops to ask). The chat streams its messages and thinking, every tool call (arguments,
  result, duration) and every image it looks at (click to enlarge, ← → to browse). Write to it at any time: while it
  works a message *steers* (read at its next step) or is queued *after the turn*. Attach or paste images.
- Header: **Stop turn** (interrupt), **Stop agent** (the process; the chat resumes when you write), **Cancel task**
  (also cancels the jobs it queued), *More…*: compact the context, thinking level, delete.
- Side panel: the final image (JPG / 16-bit TIFF downloads; also in the dataset's Export tab), the agent's summary,
  its plan (todo list), other outputs, running jobs, the goal.
- **Skills**: the agent's playbooks (shipped ones update with the studio until edited), its `NOTES.md` and the system
  prompt - read and edit them; the agent maintains them as it learns.

## How it works

```
web UI ──SSE / REST──▶ webui/agent (routes, tasks, omp bridge) ──stdio NDJSON──▶ omp --mode rpc (one per task)
                                 ▲                                                   │ built-in tools: bash, eval (Python),
                                 │ /mcp/<task> (bearer token, MCP Streamable HTTP)   │ read/write/edit, grep/glob, todo,
                                 └────────────────────────────────────────────────── │ web_search
                                     studio tools ─▶ job queue (Siril, tools, pipeline) ─▶ the same queue as the UI's jobs
```

- One `omp` process per open task (`AGENT_MAX_RUNNING`, default 2), its own agent directory
  (`OUTPUT_DIR/agent/tasks/<id>/omp`: models.yml, config.yml, mcp.json) and session folder (resumed after restarts).
  The shared workspace `OUTPUT_DIR/agent/workspace` is its cwd: `.omp/skills/`, `.omp/SYSTEM.md`, `NOTES.md`,
  `scripts/`, `reference/` (the Siril 1.4.4 command reference, generated from the binary).
- Tasks queue: at most *Tasks working at once* (default 1) work on their own; the rest wait in order. An agent idle with
  nobody watching stops after *idle minutes*; a job it started that ends wakes it. After a server restart, tasks that
  were working are queued again and resume their session with a note about the interruption.
- Heavy operations (pipeline stages, Siril scripts, tool runs, plate solves) are jobs of kind `agent` / the pipeline
  kinds in the server's queue: one at a time, shown in the Jobs tab, cancellable. The pipeline's auto-finish and
  hyper-tune are never used by the agent.
- The agent's processes run as the server's user with its `HOME` / `USER` (RC-Astro's licence identity).

### MCP tools (server `studio`)

| Area | Tools |
|---|---|
| Overview | `status`, `list_datasets`, `inspect_folder`, `inspect_dataset`, `fits_header` |
| Preprocessing aids | `stage_lights` (symlinks a dataset's subs as Siril sequences in the work folder: Siril cannot `cd` into the read-only library), `sequence_report` (per-sub FWHM / roundness / background / stars / rotation from a registered `.seq`), `normalise_subs` (registered subs on one photometric scale, in place), `blend_exposures` (stacks of short and long exposures into one linear image) |
| Pipeline | `pipeline_options`, `run_pipeline`, `frame_selection`, `render`, `plan_mosaic`, `wait_job`, `cancel_job` |
| Siril and tools | `siril` (live siril-cli session), `siril_run` (one-shot script via the job queue), `run_tool`, `plate_solve`, `siril_scripts` |
| The pipeline's own steps | `run_tool` `hms` (VeraLux HyperMetric Stretch), `palette` (Foraxx, SHO, HOO ... with normalised OIII), `own_colour` (saturation up to the linear data's), `survey_bge` (gradient against the sky survey): `webui/agent/craft.py`, the same code the pipeline runs |
| Eyes | `view_image`, `compare_images` |
| Numbers | `image_stats`, `histogram`, `background_map`, `star_analysis`, `diff_images`, `quality_report` |
| Reference | `object_info`, `objects_in_field`, `reference_image` (survey cut on the image's own WCS, Wikipedia, NASA, URL) |
| Geometry | `rotate_image` (0 / 90 / 180 / 270 degrees clockwise from as shot: exact quarter turn of a FITS, plate solution carried over, 0 cancels a turn) |
| Delivery | `save_output` (`rotation`: the delivered picture's orientation), `finish_task` |

### API for other programs

`POST /api/v1/agent/tasks` with `path` / `paths`, `goal`, `client_ref` (idempotent), `unattended` (default true),
`title`; `GET /api/v1/agent/tasks[/{id}]` (`state`, `position`, `terminal`, `summary`, `outputs` with download URLs,
`chat_url`); `POST .../message`, `POST .../cancel`; `GET .../files/{name}`. `GET /api/v1` reports `agent.enabled` /
`configured` / `working` / `queued`.

## Prompt and skills

`agent/SYSTEM.md` sets the standard a finished picture is judged by (the object dominates, stars serve it, dark neutral
sky, rich true colour, real detail, composed frame, nothing synthetic), the working order (a complete picture by the
standard route first, improvements after), what to do when the owner rejects a picture, and the owner's rules.
The skills are the procedures, written from runs on real data in the container:

| skill | holds |
|---|---|
| `processing-workflow` | the seven phases, each with its product, its closing check and its skill |
| `siril-commands` | the verified preprocessing chain (stage, calibrate, merge, register, select, drizzle / demosaic, stack), the linear single-image commands, pixel math, pitfalls |
| `stretching-finishing` | the development, as the studio's own finishing chain run by hand: sky neutralisation, Statistical Stretch, denoise, palette, object mask, CLAHE local contrast, `ght -sat`, Seti star stretch, screen + DSA star reduction, `unpurple`, black point and sky level, crop; other stretches; super-resolution |
| `narrowband-color` | SPCC (broadband and narrowband mode), dual-band palettes in pixel math, OIII balance, mono combinations |
| `image-assessment` | the first-glance test, the standard point by point, the comparison with a published picture, gates as pointers |
| `external-tools` | which tool at which stage, start values, the check after each, measured pitfalls |
| `data-formats`, `mosaics`, `reference-imagery`, `community-scripts`, `pipeline-studio`, `skill-writing` | inputs, mosaics, references, community scripts, the studio pipeline (on request only), recording lessons |

The agent may edit skills as it learns (`skill-writing` sets the bar); an edited skill no longer follows the shipped
version, and **Skills** in the web UI shows which ones differ.

## Rules the agent follows

The shipped system prompt encodes the owner's rules: the owner's instructions first; Siril and the tools do the
processing (no hand-written stretches or compositing code); no synthetic light (no inpainting, synthetic stars or pasted
reference data); colour from the data; the user's chosen tools run as chosen (no silent substitutions); published
methods and measurements rather than constants fitted to one dataset; measure rather than assume; quality gates are
pointers, not goals; fix defects at their cause before delivering; the library stays read-only.
