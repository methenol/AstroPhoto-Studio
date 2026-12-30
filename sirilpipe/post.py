"""The post-stack stages of the Siril backend: Restore, Star removal, Auto-finish, Export, preview.

``session.py`` calls the five functions below with the session folder (the layout of DESIGN section 3):

    restore(dir, stack_meta, stack_params, params, progress, checkpoint)       -> restore_meta   (linear.fits)
    remove_stars(dir, stack_meta, params, stack_params, progress, checkpoint)  -> starnet_meta   (starless.fits, stars.fits)
    autofinish(dir, stack_meta, params, progress, checkpoint)                  -> {"params", "report"}
    export(dir, stack_meta, params, export_opts, progress, checkpoint)         -> {"jpg", "tif", "json", "size"}
    preview_jpeg(dir, stack_meta, params, max_side=1600)                       -> bytes

Every step has a chain of alternatives and records which one ran (``restore_meta.json``): a tool that is
missing, unlicensed (RC-Astro exit 77) or failing raises :class:`tools.ToolUnavailable` / ``ToolError`` and the
next one takes over; nothing is ever inpainted or synthesised (project rule): photons resolve to star or sky.
"""
from __future__ import annotations

import json
import math
import os
import re
import threading
import time
from datetime import datetime

import cv2
import numpy as np

from . import skyref as skyref_mod, export as export_mod
from . import finish, fitsio, gates, haleak, pro, sii as sii_mod, tools
from .siril import SirilError, SirilRunner
from .tools import ToolError, ToolUnavailable
from .util import Cancelled

PLATESOLVE_PAUSE = float(os.environ.get("PLATESOLVE_PAUSE", 20))   # seconds between catalogue retries
SPCC_ATTEMPTS = 2                                                      # SPCC once more after a failed / crashed catalogue download (Siril resumes from its spcc-cache)
SPCC_RETRY_PAUSE = float(os.environ.get("SPCC_RETRY_PAUSE", 5))
# Deconvolution is chosen per region: ``deconv_method`` = the objects (nonstellar structure), ``deconv_stars_method`` = the stars; each one of
DECONV_TOOLS = ("auto", "bxt", "graxpert", "rl", "imagemm", "none")
# the single choice before the split, still accepted: GraXpert's models named in deconv_method -> (objects, stars)
LEGACY_DECONV = {"graxpert_obj": ("graxpert", "none"), "graxpert_stellar": ("none", "graxpert"), "graxpert_both": ("graxpert", "graxpert")}
GRAXPERT_DECONV = {"both": ("obj", "stellar"), "objects": ("obj",), "stars": ("stellar",)}   # region -> GraXpert models, in order (objects then stars)
STAR_MASK_K = 1.0        # a star's footprint ends where its fitted Moffat profile falls to STAR_MASK_K x the sky noise
CC_SUPERRES_SCALES = (2, 3, 4)   # the scales the Cosmic Clarity super-resolution models exist for
RL_TIMEOUT = float(os.environ.get("RL_TIMEOUT", 1800))      # Siril's Richardson-Lucy: ~40 s / iteration on a loaded 8 MP frame

# Siril failing = a failed script, or the binary not being startable at all (no Siril on a dev machine)
SIRIL_FAILS = (SirilError, OSError)

try:
    from . import __version__
except Exception:                                     # pragma: no cover
    __version__ = "2.0.0"


# =========================================================================== parameters

# Processing parameters (api-contract section 3).  Same keys and defaults as the old backend so older
# clients keep working; keys that have no effect any more stay accepted and are listed in the sidecar's
# ``ignored_params`` (see IGNORED_KEYS).
DEFAULTS: dict = {
    # linear stage
    "crop": True, "crop_threshold": 1.0,
    "background": True, "bg_method": "auto", "bg_correction": "subtract", "bg_degree": 2, "bg_smoothing": 0.5,
    "white_balance": "auto", "spcc_sensor": "auto", "spcc_filter": "auto", "spcc_white_ref": "average_spiral_galaxy",
    "denoise": 0.95, "deconvolution": 0.7, "restored_resolution": 1.0,
    # non-linear stage (the professional chain of pro.py; the published values, source at each use there)
    "palette": "auto", "oiii_boost": 1.0, "synthetic_luminance": 0.0,
    "stretch_method": "hms", "stretch": 0.10, "auto_stretch": True, "hdr": 0.5, "contrast": 4.0,
    "color_preservation": 0.2,
    "star_separation": True, "star_removal": "auto", "star_reduction": 0.4, "star_intensity": 1.0,
    "star_saturation": 1.2, "halo_suppress": 0.6, "star_color_preservation": 0.5,
    "saturation": 1.0, "chroma_denoise": 0.95, "luminance_denoise": 0.8, "oiii_unmix": False,
    "local_contrast": 0.8, "scnr": 0.0, "black_point": 0.0, "brightness": 0.0, "sharpen": 0.0,
    # colour grade (finish.color_grade): neutral by default
    "grade_amount": 1.0, "grade_temperature": 0.0, "grade_tint": 0.0, "grade_warm_hue": 0.0, "grade_warm_sat": 1.0,
    "grade_cool_hue": 0.0, "grade_cool_sat": 1.0, "grade_contrast": 0.0,
}

# Every key of DEFAULTS has an effect: crop / crop_threshold reach the stack job through stack_params (webui.server copies them), restored_resolution is the ImageMM
# super-resolution factor (session.run_denoise), the others are steps of pro.Finisher.  Nothing is silently ignored.
IGNORED_KEYS: tuple = ()


# Honoured but not part of the 47-key API contract (DEFAULTS): ``star_stretch`` is the Seti Astro Star Stretch amount (5 when absent), ``stretch_boost`` the
# Statistical_Stretch.py curves boost (0 when absent), ``hdr_method`` the highlight tool (auto: the stretch's own, GHS HP / Statistical Stretch -hdr; wavescale: Seti Wavescale
# HDR), ``ghs_d2`` the D of the second GHS pass (Siril -D scale, "small": 1), ``hubble_formula`` the formula preset of Hubble_Palette_from_Dual-Band_OSC.py (auto: Classic,
# Improved with oiii_unmix / hoo_improved), ``sii_stack`` the folder name of the broadband stack the SII is measured from (sii.py; synthetic: from Ha).
EXTRA_KEYS = ("star_stretch", "stretch_boost", "hms_color_grip", "hms_shadow_convergence", "hms_convergence", "hdr_method", "ghs_d2", "starnet_stride", "hubble_formula", "sii_stack",
              "cc_sharpen", "cc_stellar_amount", "cc_nonstellar_amount", "cc_denoise", "cc_denoise_model",
              "bxt_mode", "bxt_auto", "bxt_sharpen_stars", "bxt_sharpen_nonstellar", "bxt_halos", "bxt_psf_diameter", "bxt_overlap", "linear_denoise_auto", "linear_denoise_strength", "nxt_iterations",
              "sky_levelling", "sky_level", "sky_median_guard", "rotation")
# Cosmic Clarity (siril-scripts CosmicClarity_Native.py) on the stretched image: off by default (an optional path); the amounts and the model are the script's defaults
EXTRA_DEFAULTS = {"stretch_boost": 0.0, "hms_color_grip": 1.0, "hms_shadow_convergence": 0.0, "hms_convergence": 3.5, "hubble_formula": "auto", "sii_stack": sii_mod.SYNTHETIC, "cc_sharpen": "off", "cc_stellar_amount": 0.5, "cc_nonstellar_amount": 0.5,
                  "cc_denoise": False, "cc_denoise_model": "full",
                  # BlurXTerminator / the linear denoiser: auto = the strengths from the measured signal-to-noise (finish.bxt_ss / bxt_sn / nxt_dn /
                  # graxpert_strength, the published ranges); off = the values below (BXT Sharpen Stars / Sharpen Nonstellar / Adjust Star Halos; the
                  # denoiser's own strength: NXT --dn, GraXpert -strength, Siril denoise -mod; NXT --it iterations, its default 2)
                  "bxt_auto": True, "bxt_sharpen_stars": 0.3, "bxt_sharpen_nonstellar": 0.55, "bxt_halos": 0.0,
                  # BlurXTerminator's mode: sharpen = its correct-only pass, then the sharpening; correct_only = the PSF correction alone (RC-Astro's
                  # "Correct Only": aberrations corrected, nothing sharpened - no detail the data does not hold).  PSF diameter 0 = BXT's Automatic PSF;
                  # tile overlap = its --overlap (default 0.2)
                  "bxt_mode": "sharpen", "bxt_psf_diameter": 0.0, "bxt_overlap": 0.2,
                  "linear_denoise_auto": True, "linear_denoise_strength": 0.7, "nxt_iterations": 2,
                  # the final sky level: off = the Midtones slider; on = the midtones that put the sky at sky_level after the black point.
                  # sky_median_guard (on) is the floor under the slider: the midtones are solved to the edge of the sky_median gate's window
                  # when the brightness would leave the sky above it, so a render is never delivered failing that gate
                  "sky_levelling": False, "sky_level": 0.10, "sky_median_guard": True,
                  # the picture's orientation: turned clockwise by 0 (none) / 90 / 180 / 270 degrees after the finishing chain (export.orient: an exact
                  # transpose, nothing resampled).  Only the delivered picture turns - the stack, the linear data and every measurement keep the
                  # sensor's orientation - and 0 puts it back as shot
                  "rotation": 0}        # extra keys with a control in the web UI (PARAM_SPEC) need a default the UI can show


def _R(group, key, label, lo, hi, step):
    return {"group": group, "key": key, "label": label, "type": "range", "min": lo, "max": hi, "step": step}


def _B(group, key, label):
    return {"group": group, "key": key, "label": label, "type": "bool"}


def _S(group, key, label, options):
    return {"group": group, "key": key, "label": label, "type": "select", "options": options}


# UI metadata: only the keys that have an effect now (labels and ranges as in webui/server.py where the
# meaning is unchanged).  spcc_sensor / spcc_filter options are completed by the server from the SPCC database.
PARAM_SPEC: list[dict] = [
    _B("Linear", "background", "Gradient removal (GraXpert AI background extraction)"),
    _S("Linear", "bg_method", "Gradient model (auto: the NSNS sky survey when the stack is plate-solved and the field is covered, else GraXpert AI; reference: the survey only; graxpert: GraXpert AI only; poly / rbf: Siril subsky)", ["auto", "reference", "graxpert", "poly", "rbf"]),
    _S("Linear", "bg_correction", "Gradient correction", ["subtract", "divide"]),
    _R("Linear", "bg_degree", "Polynomial degree (poly model)", 1, 4, 1),
    _R("Linear", "bg_smoothing", "Gradient smoothing", 0, 1, 0.05),
    _S("Linear", "white_balance", "Colour calibration (auto: Siril SPCC with Gaia)", ["auto", "stars", "background", "none"]),
    _S("Linear", "spcc_sensor", "Colour calibration: camera sensor", ["auto"]),
    _S("Linear", "spcc_filter", "Colour calibration: filter", ["auto"]),
    _S("Linear", "spcc_white_ref", "Colour calibration: white reference", ["average_spiral_galaxy", "g2v"]),
    _R("Linear", "denoise", "Light denoise before stretch (the tool: Integration & options > Noise reduction; NoiseXTerminator, GraXpert or Siril)", 0, 1, 0.05),
    _R("Linear", "deconvolution", "Deconvolution strength (the tool: Integration & options > Deconvolution; BlurXTerminator on/off, Richardson-Lucy blend, GraXpert -strength)", 0, 1, 0.05),
    # BlurXTerminator: shown in the Integration & options panel beside the Deconvolution tools ("host": "options")
    {**_S("Linear", "bxt_mode", "BlurXTerminator mode (sharpen: its correct-only pass, then the sharpening below; correct_only: RC-Astro's Correct Only "
          "- the PSF aberrations corrected, nothing sharpened, no detail the data does not hold)", ["sharpen", "correct_only"]), "host": "options"},
    {**_B("Linear", "bxt_auto", "BlurXTerminator strengths from the signal-to-noise (off: the three values below)"), "host": "options"},
    {**_R("Linear", "bxt_sharpen_stars", "BlurXTerminator Sharpen Stars (when not from the signal-to-noise)", 0, 0.7, 0.01), "host": "options"},
    {**_R("Linear", "bxt_sharpen_nonstellar", "BlurXTerminator Sharpen Nonstellar (when not from the signal-to-noise)", 0, 1, 0.01), "host": "options"},
    {**_R("Linear", "bxt_halos", "BlurXTerminator Adjust Star Halos (when not from the signal-to-noise)", -0.5, 0.5, 0.01), "host": "options"},
    {**_R("Linear", "bxt_psf_diameter", "BlurXTerminator PSF diameter in px (0: its Automatic PSF, measured on the image's stars; sharpening only)", 0, 8, 0.1), "host": "options"},
    {**_R("Linear", "bxt_overlap", "BlurXTerminator tile overlap (its --overlap; default 0.2)", 0, 0.5, 0.05), "host": "options"},
    _B("Linear", "linear_denoise_auto", "Linear denoise strength from the signal-to-noise x the Light denoise slider (off: the strength below)"),
    _R("Linear", "linear_denoise_strength", "Linear denoise: the tool's own strength (NXT --dn, GraXpert -strength, Siril -mod; when not from the signal-to-noise)", 0, 1, 0.01),
    _R("Linear", "nxt_iterations", "NoiseXTerminator iterations (--it, when not from the signal-to-noise; NXT's default 2)", 1, 5, 1),
    _S("Stretch", "stretch_method", "Stretch tool (hms: VeraLux HyperMetric Stretch, the default: keeps the channel ratios, so bright cores keep their colour; statstretch: Seti Astro Statistical Stretch; ghs2: Siril ght, the GHS two-pass recipe; autoghs, modasinh, autostretch: Siril commands)",
       ["hms", "statstretch", "ghs2", "autoghs", "modasinh", "autostretch"]),
    _R("Stretch", "stretch", "Background level after the stretch (Brecher 0.09-0.11) / Statistical Stretch median target for a small target", 0.04, 0.35, 0.01),
    _R("Stretch", "stretch_boost", "Statistical Stretch curves boost (the script's 0-1): lifts the midtones above the median (more boost compresses the bright parts)", 0, 1, 0.05),
    _R("Stretch", "hms_color_grip", "HyperMetric Color grip: 1 = every pixel keeps its channel ratios (strongest, most separated colour), 0 = each channel stretched by itself (softer colour, closer to Statistical Stretch)", 0, 1, 0.05),
    _R("Stretch", "hms_shadow_convergence", "HyperMetric Shadow convergence: releases the Color grip in the dark parts only, so faint haze and colour noise are less tinted (0 = off)", 0, 3, 0.1),
    _R("Stretch", "hms_convergence", "HyperMetric Color convergence: how bright a part must be before its colour fades to white (lower = bright parts go pale sooner)", 1, 10, 0.1),
    _R("Stretch", "hdr", "Highlights (bright cores): 0 = off, 1 = the published values (HyperMetric Protect highlights b: 0.5 = its default 6; GHS HP < 1, Statistical Stretch -hdr 0.15, Wavescale HDR 1.5)", 0, 1.5, 0.05),
    _R("Stretch", "contrast", "GHS second pass: local intensity b (3-5, ghsastro)", 0.25, 13, 0.25),
    _B("Stretch", "auto_stretch", "Adapt the background to the object's size (frame-filling object: top of Brecher's band)"),
    _R("Stretch", "color_preservation", "Colour model of the GHS stretch (Siril ght: <0.33 independent channels, <0.66 even luminance, else human-weighted luminance = colour preserving)", 0, 1, 0.05),
    _S("Colour", "palette", "Palette (dual-band; hoo, hoo_improved: the lines as recorded, by the Hubble_Palette_from_Dual-Band_OSC.py script; Hubble-like, OIII raised to the level of Ha first: "
              "foraxx gold / red fronts and teal cavities, sho gold and blue, hso / osh / ohs / hos the other mappings, with a synthetic SII, nbn: narrowband normalisation; hoo_warm)", ["auto", "natural", "hoo", "hoo_improved", "sho", "hso", "osh", "ohs", "hos", "foraxx", "hoo_warm", "nbn"]),
    _S("Colour", "hubble_formula", "Hubble palette formulas (auto: the lines normalised to Ha, SII = Ha^1.4; the others derive the lines with the script's own presets, normalised to Ha the same way): classic OIII = (G+B)/2, SII = (Ha+OIII)/2; "
              "improved OIII = (G+B-0.3R)/2, SII = 0.3R; advanced; nonlinear_s2 SII = 0.3 R^1.4", ["auto", "classic", "improved", "advanced", "nonlinear_s2"]),
    # its choices are the dataset's own (GET /api/sii_stacks fills them in); only palettes with SII read it
    {**_S("Colour", "sii_stack", "SII source of the Hubble-like palettes (synthetic: derived from Ha; or a UV/IR-cut stack of the same field from the same telescope: SII measured from the two filters; its broad structure is set by the NSNS sky survey, as for the background, its detail by your stacks. "
          "Needs hours of data in both, without dew or haze; says so when there is no SII to measure)", [sii_mod.SYNTHETIC]), "choices": "sii_stacks"},
    _R("Colour", "oiii_boost", "OIII boost of the narrowband normalisation (foraxx, nbn and the Hubble-like palettes): higher = more teal / blue", 0.5, 3, 0.05),
    _R("Colour", "synthetic_luminance", "Ha as luminance (dual-band): share of the lightness taken from the Ha plane (Siril rgbcomp -lum)", 0, 1, 0.05),
    _B("Colour", "oiii_unmix", "Remove the Ha leak from OIII (palette auto: Improved OIII = (G + B - 0.3 R) / 2 instead of Classic)"),
    _R("Colour", "saturation", "Colour strength (Siril ght -sat under the subject mask). HyperMetric Stretch: relative to the data, 1 = as colourful as the subject's own linear light; SHO-like palettes, foraxx and NBN: relative to the palette, 1 = its own colours, 1.5 - 2 = vivid; the other stretches: the picture's mean saturation x this, 1 = untouched. Below 1 = less colour, 0 = grey", 0, 4, 0.05),
    _R("Colour", "chroma_denoise", "Colour noise reduction (NoiseXTerminator --dc, 0.9-1.0; Cosmic Clarity's colour strength)", 0, 1, 0.05),
    _R("Colour", "scnr", "SCNR (Siril rmgreen; broadband, and the dual-band palettes with Ha in green: sho, ohs)", 0, 1, 0.05),
    _B("Stars", "star_separation", "Process stars separately"),
    _S("Stars", "star_removal", "Star removal (auto: StarXTerminator, else StarNet2; darkstar: Cosmic Clarity DarkStar)", ["auto", "sxt", "starnet", "darkstar", "none"]),
    _R("Stars", "star_reduction", "Star reduction strength (DSA star reduction value = 0.5 x (1 - this); published 0.4-0.6; 1 = starless)", 0, 1, 0.05),
    _R("Stars", "star_intensity", "Star brightness (1 = as stretched)", 0, 1.5, 0.05),
    _R("Stars", "star_saturation", "Star colour (Siril satu on the stars, 1 = none)", 0, 2.5, 0.05),
    _R("Stars", "star_color_preservation", "Colour-preserving star stretch (LRGB: stretched lightness with the linear colour ratios, blended by this)", 0, 1, 0.05),
    _R("Stars", "halo_suppress", "Halo suppression (Siril unpurple with a star mask: blue / purple halos)", 0, 1, 0.05),
    _R("Detail", "luminance_denoise", "Noise reduction of the stretched starless image (NoiseXTerminator --dn, 0.6-0.85, or Cosmic Clarity's luminance strength; GraXpert denoise as the fallback). This is the floor, not the ceiling: if the sky the tool leaves is still noisier than the sky_pixel_noise gate, the same tool is re-run harder - up to its own maximum, at most three extra passes - and a harder pass that breaks another gate is refused", 0, 1, 0.05),
    # Cosmic Clarity Sharpen / Denoise: shown in the Integration & options panel beside the linear Deconvolution / Noise reduction tools ("host": "options")
    {**_S("Detail", "cc_sharpen", "Cosmic Clarity Sharpen (on the stretched image; in addition to or, with Deconvolution off, instead of the linear deconvolution)",
          ["off", "both", "stellar", "nonstellar"]), "host": "options"},
    {**_R("Detail", "cc_stellar_amount", "Cosmic Clarity Sharpen: stellar amount (script default 0.5)", 0, 1, 0.05), "host": "options"},
    {**_R("Detail", "cc_nonstellar_amount", "Cosmic Clarity Sharpen: non-stellar amount (script default 0.5)", 0, 1, 0.05), "host": "options"},
    {**_B("Detail", "cc_denoise", "Cosmic Clarity Denoise instead of NoiseXTerminator on the stretched starless image (strengths: the two noise sliders)"), "host": "options"},
    {**_S("Detail", "cc_denoise_model", "Cosmic Clarity Denoise model (the script's Full / Lite / Walking Noise)", ["full", "lite", "walking"]), "host": "options"},
    _R("Detail", "local_contrast", "Local contrast (Siril clahe under a background mask; blend 0.4 x this, 0.5 = the lowest published strength)", 0, 2, 0.05),
    _R("Detail", "sharpen", "Final sharpening (Siril unsharp under the subject mask, after the noise reduction)", 0, 1.5, 0.05),
    _R("Finish", "black_point", "Black point", 0, 0.2, 0.005),
    _R("Finish", "brightness", "Midtones", -1, 1, 0.05),
    _B("Finish", "sky_levelling", "Final sky level: set the midtones so that the sky ends at the level below (instead of the Midtones slider)"),
    _R("Finish", "sky_level", "Final sky level (with the option above; the sky gate is 0.08-0.12)", 0.05, 0.15, 0.005),
    _B("Finish", "sky_median_guard", "Keep the sky inside its own gate: when the Midtones slider would leave the sky above the 0.08-0.12 gate, solve the midtones to the edge of the gate instead (off ships the slider exactly as set)"),
    # the orientation is chosen in the Process tab's viewer toolbar (None / 90 / 180 / 270 degrees clockwise), not among the sliders ("host": "viewer")
    {**_S("Finish", "rotation", "Orientation: the finished picture turned clockwise by 0 (none, as shot) / 90 / 180 / 270 degrees - an exact quarter turn of the pixels "
          "after the finishing chain, so the stack and every measurement keep the sensor's orientation", [0, 90, 180, 270]), "host": "viewer"},
    _R("Grade", "grade_amount", "Grade strength", 0, 1, 0.05),
    _R("Grade", "grade_temperature", "Temperature (cool - warm)", -1, 1, 0.05),
    _R("Grade", "grade_tint", "Tint (green - magenta)", -1, 1, 0.05),
    _R("Grade", "grade_warm_hue", "Warm hues: shift (magenta - yellow)", -1, 1, 0.05),
    _R("Grade", "grade_warm_sat", "Warm hues: saturation", 0, 2, 0.05),
    _R("Grade", "grade_cool_hue", "Cool hues: shift (green - blue)", -1, 1, 0.05),
    _R("Grade", "grade_cool_sat", "Cool hues: saturation", 0, 2, 0.05),
    _R("Grade", "grade_contrast", "Object contrast (S-curve)", -1, 1, 0.05),
    _B("Linear", "crop", "Auto-crop the stacking edges (stack job)"),
    _R("Linear", "crop_threshold", "Crop: minimum frame coverage (stack job)", 0.1, 1.0, 0.05),
    _R("Linear", "restored_resolution", "ImageMM super-resolution factor r (deconvolution imagemm)", 1, 3, 1),
]

# Same presets as before ("Balanced" = DEFAULTS); only keys that are still honoured matter.
PRESETS: dict = {
    "Balanced": {},
    "Vivid nebula": {"saturation": 1.4, "local_contrast": 0.8, "stretch": 0.10, "contrast": 4.0, "oiii_boost": 1.0,
                     "star_reduction": 0.6, "star_intensity": 0.8},
    "Starless-ish": {"star_reduction": 0.8, "star_intensity": 0.45, "local_contrast": 1.0},
    "Galaxy / broadband": {"palette": "natural", "stretch": 0.10, "contrast": 4.0, "saturation": 1.1,
                           "local_contrast": 0.8, "star_reduction": 0.4, "bg_degree": 2},
    "Natural colour": {"palette": "natural", "saturation": 1.0, "scnr": 0.6},
    "Deep & dark": {"stretch": 0.06, "black_point": 0.0, "contrast": 5.0, "local_contrast": 0.8},
}

# Sensor / filter mapping for Siril's SPCC database (workflows.md 7.3, Naztronomy FILTER_COMMANDS_MAP).
# Narrowband wavelengths for the DWARF Duo-Band filter: Naztronomy 2.0.7 (Ha 656.28 nm / 18 nm, OIII 500.70 nm / 30 nm
# for both G and B; an approximation, as siril.md 11 notes).
SPCC_NARROWBAND = ["-narrowband", "-rwl=656.28", "-rbw=18", "-gwl=500.70", "-gbw=30", "-bwl=500.70", "-bbw=30"]
SPCC_WHITE_REF = {"average_spiral_galaxy": "Average Spiral Galaxy", "g2v": "Star, type G2(v)"}


# =========================================================================== helpers

def _p(session: str, *parts: str) -> str:
    return os.path.join(session, *parts)


def _load_json(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _save_json(path: str, doc: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1, default=export_mod._json_default)
    os.replace(tmp, path)


def _flag(v) -> bool:
    """A boolean setting that may arrive as a string ("false", "0", "off": an API client, a lab study's categorical)."""
    if isinstance(v, str):
        return v.strip().lower() not in ("", "0", "false", "off", "no", "none")
    return bool(v)


def _sanitize(arr: np.ndarray) -> np.ndarray:
    """Finite and within [0, 1] (the tools rescale anything else and the inverse would be lost).  A tiny
    negative excess (background subtraction) is clipped; values above 1 (SPCC gains) are scaled in by the maximum."""
    arr = np.nan_to_num(arr.astype(np.float32, copy=False), nan=0.0, posinf=1.0, neginf=0.0)
    mx = float(arr.max())
    if 1.0 < mx <= 4.0:
        arr = arr / np.float32(mx)
    return np.clip(arr, 0.0, 1.0)


RL_PSF_HALF = 20                 # px: the empirical PSF's half size (41 x 41)
RL_PSF_MIN_STARS = 10
RL_DERING_SIGMA = 3.0            # RL's local deringing: the result held at the local background - this many sigma


def empirical_psf(img: np.ndarray, half: int = RL_PSF_HALF, nmax: int = 200) -> tuple[np.ndarray | None, int]:
    """The image's PSF from its own stars: isolated (no other detection inside the cut-out), unsaturated (< half the image's
    maximum) stars 50 sigma above a 36 px median background, each centred to sub-pixel accuracy (bicubic shift by its
    Gaussian-weighted centroid), its ring at ``half`` px subtracted, normalised to unit sum, median-combined, cut at
    ``half`` - 1 px, made point-symmetric and non-negative.  (None, n) with fewer than RL_PSF_MIN_STARS stars."""
    from scipy import ndimage as _nd
    g = np.nan_to_num(np.asarray(img, np.float32))
    hp = g - cv2.blur(g, (3, 3))
    nz = 1.4826 * float(np.median(np.abs(hp - np.median(hp)))) / math.sqrt(8.0 / 9.0)
    if nz <= 0:
        return None, 0
    bg = _nd.median_filter(g[::4, ::4], 9)
    bg = cv2.resize(bg, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_LINEAR)
    d = cv2.GaussianBlur(g, (0, 0), 1.0) - bg
    pk = (d == _nd.maximum_filter(d, 9)) & (d > 50.0 * nz) & (g < 0.5 * float(g.max()))
    ys, xs = np.nonzero(pk)
    o = np.argsort(-d[ys, xs])
    ys, xs = ys[o], xs[o]
    allp = np.stack([xs, ys], 1).astype(np.float64)
    R = half + 4
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
    rr = np.hypot(yy, xx)
    yh, xh = np.mgrid[-half:half + 1, -half:half + 1]
    inner = np.hypot(yh, xh) <= half - 2
    cuts = []
    for y, x in zip(ys, xs):
        if not (R < y < g.shape[0] - R - 1 and R < x < g.shape[1] - R - 1):
            continue
        if int((np.hypot(allp[:, 0] - x, allp[:, 1] - y) <= R * math.sqrt(2.0)).sum()) > 1:      # (no other star in the cut-out)
            continue
        c = g[y - R:y + R + 1, x - R:x + R + 1].astype(np.float64)
        w = np.clip(c - np.median(c), 0, None) * np.exp(-rr ** 2 / 8.0)
        if w.sum() <= 0:
            continue
        cx, cy = float((w * xx).sum() / w.sum()), float((w * yy).sum() / w.sum())
        c = cv2.warpAffine(c.astype(np.float32), np.float32([[1, 0, -cx], [0, 1, -cy]]), c.shape[::-1], flags=cv2.INTER_CUBIC)
        c = c - np.median(c[(rr >= half - 2) & (rr <= half + 2)])
        c = c[4:-4, 4:-4]
        sm_ = float(c[inner].sum())
        if sm_ <= 0:
            continue
        cuts.append(c / sm_)
        if len(cuts) >= nmax:
            break
    if len(cuts) < RL_PSF_MIN_STARS:
        return None, len(cuts)
    p = np.median(np.stack(cuts), 0)
    p[np.hypot(yh, xh) > half - 1] = 0.0
    p = np.clip(p, 0.0, None)
    p = 0.5 * (p + p[::-1, ::-1])
    return (p / p.sum()).astype(np.float32), len(cuts)


def rl_dering(before: np.ndarray, out: np.ndarray, k: float = RL_DERING_SIGMA) -> tuple[np.ndarray, int]:
    """RL's result ``out`` (C, H, W) not below min(local background - ``k`` sigma, ``before``), per channel: the background
    of ``before`` under its stars (veralux_imagemm.local_background with the stars' discs - the light just outside each
    star, not a coarse mesh under a galaxy's bulge), sigma its pixel noise.  Returns (result, pixels raised)."""
    from . import veralux_imagemm as V
    C = before.shape[0]
    g = np.asarray(before[1] if C > 1 else before[0], np.float32)
    def _noise(a):
        hp_ = a - cv2.blur(a, (3, 3))
        return 1.4826 * float(np.median(np.abs(hp_ - np.median(hp_)))) / math.sqrt(8.0 / 9.0)
    nz = _noise(g)
    if nz <= 0:
        return out, 0
    psf, _ = empirical_psf(g)
    if psf is not None:
        yh, xh = np.mgrid[:psf.shape[0], :psf.shape[1]]
        rp = np.rint(np.hypot(yh - psf.shape[0] // 2, xh - psf.shape[1] // 2)).astype(int)
        prof = np.array([psf[rp == j].mean() if (rp == j).any() else 0.0 for j in range(V.LOCAL_R_MAX + 2)]) / float(psf.max())
    else:
        prof = None
    pts = V._detect_stars(g, nz, [])
    discs: list = []
    src = V.ImageMMEngine._source_mask(g, pts, nz, radii=discs, psf_profile=prof) if pts else None
    bg = V.local_background(np.asarray(before, np.float32), np.ones(before.shape, bool), src, discs=discs)
    lb = np.stack([np.minimum(bg[c] - k * _noise(np.asarray(before[c], np.float32)), before[c]) for c in range(C)])
    raised = out < lb
    return np.where(raised, lb, out).astype(np.float32), int(raised.sum())


def normalise_scale(arr: np.ndarray) -> tuple[np.ndarray, float]:
    """Bring a stack to a known scale: peak = 1.0.  DWARF 3 data is 12-bit (the stack peaks near 0.0625), Seestar and
    ASI585 are 16-bit.  Done explicitly, once, in the restore (and for a stack-only export) so that no tool's implicit
    rescale (GraXpert / RC-Astro rescale out-of-range input) can change the linear relation between files.
    The factor is recorded in restore_meta.json (``scale``)."""
    peak = float(np.percentile(arr[:, ::7, ::7], 99.999)) if arr.size else 1.0
    peak = max(peak, float(arr.max()) * 0.5, 1e-6)
    if peak < 0.5:
        k = float(min(1.0 / float(arr.max()), 64.0)) if arr.max() > 0 else 1.0
        return (arr * np.float32(k)).astype(np.float32), k
    return arr, 1.0


def cc_superres_factor(stack_params: dict | None) -> float:
    """The Cosmic Clarity super-resolution factor asked for (``superres_method`` = cosmic_clarity, ``scale`` > 1), else 0.  Its models exist for 2, 3 and 4 only:
    another scale is returned as it is and the export records that it cannot run (no rounding to a scale nobody chose)."""
    sp = stack_params or {}
    if str(sp.get("superres_method") or "drizzle") != "cosmic_clarity":
        return 0
    try:
        want = float(sp.get("scale", 1.0) or 1.0)
    except (TypeError, ValueError):
        return 0
    if want <= 1.0:
        return 0
    return int(want) if want in CC_SUPERRES_SCALES else want


def _has_wcs(header) -> bool:
    return all(k in header for k in ("CTYPE1", "CRVAL1", "CRPIX1")) and any(k in header for k in ("CD1_1", "PC1_1", "CDELT1"))


def _dual_band(meta: dict, header=None) -> bool:
    # a stored False only says that the filter's name was not known when the stack was made (the DWARF mini's "HO" until 2026-12-23: its stacks were
    # colour-calibrated as broadband and every palette was silently ignored), so a name known today decides
    if meta.get("is_dualband"):
        return True
    if meta.get("is_dualband") is not None and meta.get("filter"):
        return finish.is_narrowband(meta["filter"])
    return finish.is_narrowband(meta.get("filter") or (header.get("FILTER") if header is not None else None))


def _write_like(path: str, arr: np.ndarray, header) -> None:
    fitsio.write_rgb(path, arr, header)


def _read_like(path: str, ref_header) -> np.ndarray:
    """Read a Siril output; rows are put back in the reference image's row order (Siril writes its own
    bottom-up order; a TOP-DOWN input would otherwise come back upside down)."""
    arr, hdr = fitsio.read_rgb(path)
    if export_mod.bottom_up(hdr) != export_mod.bottom_up(ref_header):
        arr = np.ascontiguousarray(arr[:, ::-1])
    return arr


class _Steps:
    """Step recorder + progress reporter shared by the stages."""

    def __init__(self, n: int, progress, checkpoint):
        self.n, self.i = n, 0
        self.progress, self.checkpoint = progress, checkpoint
        self.records: list[dict] = []

    def begin(self, msg: str) -> None:
        self.i += 1
        self.check()
        if self.progress:
            self.progress(min(self.i, self.n), self.n, msg)

    def sub(self, _i=None, _n=None, msg: str = "") -> None:
        """Sub-progress from a tool: keep our step counters, show the tool's message."""
        if self.progress and msg:
            self.progress(min(self.i, self.n), self.n, msg)

    def check(self) -> None:
        if self.checkpoint:
            self.checkpoint()

    def add(self, step: str, tool: str, status: str = "done", seconds: float = 0.0, note: str = "", **params) -> dict:
        rec = {"step": step, "tool": tool, "status": status, "seconds": round(seconds, 1), "params": params}
        if note:
            rec["note"] = note
        self.records.append(rec)
        return rec


def _siril_run(work: str, steps: _Steps, script: str, stage: str, expect=(), timeout: float | None = None) -> object:
    runner = SirilRunner(work, progress=steps.sub, checkpoint=steps.checkpoint, timeout=timeout)
    return runner.run(script, stage, expect=list(expect))


def _siril_image(work: str, steps: _Steps, name: str, arr: np.ndarray, header, body: str, stage: str,
                 with_log: bool = False, timeout: float | None = None):
    """Write ``arr``, run ``load name_in; <body>; save name_out`` in Siril, read the result back.

    Returns ``(array, header_out)``, plus the interesting lines of Siril's log when ``with_log`` (SPCC prints
    its fitted factors there).  The caller's arrays are bottom-up (Siril's own order), so the rows come back
    in the same order."""
    fin, fout = os.path.join(work, f"{name}_in.fit"), os.path.join(work, f"{name}_out.fit")
    if os.path.exists(fout):
        os.remove(fout)
    _write_like(fin, arr, header)
    try:
        res = _siril_run(work, steps, f"load {name}_in\n{body}\nsave {name}_out\n", stage, expect=[f"{name}_out.fit"],
                         timeout=timeout)
        out, hdr = fitsio.read_rgb(fout)
        if export_mod.bottom_up(hdr) != export_mod.bottom_up(header):
            out = np.ascontiguousarray(out[:, ::-1])
        if with_log:
            keep = [ln for ln in res.tail if re.search(r"spcc|gaia|white|factor|K[012]|catalog|stars", ln, re.I)][-8:]
            return out, hdr, keep
        return out, hdr
    finally:
        for f in (fin, fout):
            if os.path.exists(f):
                os.remove(f)


def _device_gpu(stack_params: dict | None) -> str:
    return str((stack_params or {}).get("device") or "auto")


# =========================================================================== restore (linear)

def spcc_arguments(header, meta: dict, p: dict) -> tuple[list[str], str]:
    """Siril ``spcc`` arguments for this camera and filter (workflows.md 7.3) and a description.

    Explicit ``spcc_sensor`` / ``spcc_filter`` win.  Raises ``ValueError`` when the camera cannot be told
    (the caller then falls back to background neutralisation)."""
    ident = " ".join(str(x) for x in (header.get("TELESCOP"), header.get("INSTRUME"), header.get("CREATOR"),
                                      header.get("CAMERA"), meta.get("instrument"), meta.get("telescope"),
                                      meta.get("kind"), meta.get("sensor")) if x).lower()
    filt = str(header.get("FILTER") or meta.get("filter") or "")
    fnorm = re.sub(r"[^a-z0-9]", "", filt.lower())
    sensor = None
    if "seestar" in ident or re.search(r"\bs(30|50)\b", ident):
        pro = "pro" in ident
        sensor = "Sony IMX585" if pro else ("ZWO Seestar S30" if "s30" in ident else "ZWO Seestar S50")
    elif "dwarf" in ident:
        sensor = "Sony IMX662" if "mini" in ident else ("Sony IMX415" if re.search(r"dwarf ?(2|ii)\b", ident) else "Sony IMX678")
    else:
        m = re.search(r"imx ?(\d{3})", ident)
        if m:
            sensor = f"Sony IMX{m.group(1)}"
        elif "585" in ident:
            sensor = "Sony IMX585"
        elif "294" in ident:
            sensor = "Sony IMX294"
        elif "533" in ident:
            sensor = "Sony IMX533"
        elif "2600" in ident or "571" in ident:
            sensor = "Sony IMX571"
    if meta.get("sensor") and not sensor:
        sensor = str(meta["sensor"])                    # stack_meta.sensor is already an SPCC oscsensor name
    if p.get("spcc_sensor") not in (None, "", "auto"):
        sensor = str(p["spcc_sensor"])
    if not sensor:
        raise ValueError("camera sensor unknown (no SPCC database entry guessed from the headers)")
    args = [f"-oscsensor={sensor}", "-catalog=gaia", f"-whiteref={SPCC_WHITE_REF.get(p.get('spcc_white_ref'), 'Average Spiral Galaxy')}"]
    desc = sensor
    if p.get("spcc_filter") not in (None, "", "auto"):
        args.append(f"-oscfilter={p['spcc_filter']}")
        desc += f" + {p['spcc_filter']}"
    elif fnorm in ("duoband", "dualband", "duo"):
        args += SPCC_NARROWBAND
        desc += " + dual-band (narrowband mode)"
    elif fnorm == "lp" and "seestar" in ident:
        args.append("-oscfilter=ZWO Seestar LP")
        desc += " + ZWO Seestar LP"
    else:
        args.append("-oscfilter=UV/IR Block")
        desc += " + UV/IR Block"
    return args, desc


def field_circle(header, shape_hw) -> tuple[float, float, float]:
    """(RA, Dec, radius) in degrees of the plate-solved field: the WCS reference point and half the diagonal from the CD / CDELT scale."""
    ra, dec = float(header["CRVAL1"]), float(header["CRVAL2"])
    if "CD1_1" in header:
        scale = float(np.sqrt(abs(float(header["CD1_1"]) * float(header.get("CD2_2", header["CD1_1"])) - float(header.get("CD1_2", 0.0)) * float(header.get("CD2_1", 0.0)))))
    else:
        scale = float(abs(float(header["CDELT1"])))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("no pixel scale in the WCS")
    h, w = shape_hw
    return ra, dec, 0.5 * scale * float(np.hypot(h, w))


def _spcc_database_present() -> bool:
    home = os.environ.get("HOME") or os.path.expanduser("~")
    return os.path.isdir(os.path.join(home, ".local", "share", "siril-spcc-database"))


def deconv_choice(stack_params: dict | None) -> tuple[str, str]:
    """(objects, stars): the deconvolution tool of each region, each one of DECONV_TOOLS.  ``deconv_method`` is the objects' tool and
    ``deconv_stars_method`` the stars'; without the latter (or "") the stars follow ``deconv_method``, the single choice before the split.
    The former GraXpert values of deconv_method (graxpert_obj / graxpert_stellar / graxpert_both) name both regions."""
    sp = stack_params or {}
    obj = str(sp.get("deconv_method") or "auto")
    stars = str(sp.get("deconv_stars_method") or "")
    if obj in LEGACY_DECONV:
        obj, follow = LEGACY_DECONV[obj]
    else:
        follow = obj
    if stars in LEGACY_DECONV:
        stars = LEGACY_DECONV[stars][1]
    return obj, stars or follow


def star_footprint_mask(work: str, steps: _Steps, arr: np.ndarray, header) -> tuple[np.ndarray, dict]:
    """(H, W) float32 mask in [0, 1] of the stars' footprints on the linear image ``arr`` (Siril's row order), for confining a whole-image
    deconvolution (Siril RL, ImageMM) to the objects or to the stars.

    Siril ``findstar`` with Moffat profiles (``setfindstar -moffat``; the default detection otherwise) fits every star; a star covers the
    pixels where its fitted profile A (1 + (r / alpha)^2)^-beta is above STAR_MASK_K x the sky noise (per pixel, of the green plane,
    the plane findstar measures): r = alpha sqrt((A / k sigma)^(1 / beta) - 1), alpha = FWHM / (2 sqrt(2^(1 / beta) - 1)), at
    least the FWHM.  The discs are softened by the median star's own Gaussian sigma (FWHM / 2.355), like a star mask's smoothing."""
    from .veralux_imagemm import siril_to_array
    H, W = arr.shape[-2:]
    lst = os.path.join(work, "starmask.lst")
    if os.path.exists(lst):
        os.remove(lst)
    fin = os.path.join(work, "starmask_in.fit")
    _write_like(fin, arr, header)
    try:
        _siril_run(work, steps, "load starmask_in\nsetfindstar reset\nsetfindstar -moffat\nfindstar -out=starmask.lst\nsetfindstar reset\n",
                   "Star mask", expect=["starmask.lst"])
    finally:
        if os.path.exists(fin):
            os.remove(fin)
    cols, rows = None, []
    with open(lst, encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.split()
            if line.startswith("#"):
                head = line.lstrip("#").replace("[px]", "").replace('["]', "").split()
                if "X" in head and "beta" in head:
                    cols = {k: head.index(k) for k in ("A", "beta", "X", "Y", "FWHMx", "FWHMy")}
                continue
            if cols and len(parts) > max(cols.values()):
                try:
                    rows.append({k: float(parts[i]) for k, i in cols.items()})
                except ValueError:
                    continue
    # the sky's per-pixel noise: MAD of the 5 px high-pass of the green plane (the plane findstar measures), over the high-pass's own factor for white noise,
    # sqrt(1 - 2 g(0) + sum g^2) = sqrt(1 - 3 / (4 pi s^2)); finish.lower_half_sigma reads 0.6 sigma on pure Gaussian noise (a relative estimate)
    g = arr[1 if arr.shape[0] > 1 else 0].astype(np.float32)
    sigma = finish.mad_sigma((g - cv2.GaussianBlur(g, (0, 0), 5.0))[::2, ::2]) / float(np.sqrt(1.0 - 3.0 / (4.0 * np.pi * 25.0)))
    mask = np.zeros((H, W), np.uint8)
    fwhms, radii, centres = [], [], []
    for st in rows:
        fwhm = max(st["FWHMx"], st["FWHMy"])
        beta = max(st["beta"], 1.0 + 1e-3)
        if not (np.isfinite(fwhm) and fwhm > 0 and np.isfinite(st["A"])):
            continue
        alpha = fwhm / (2.0 * np.sqrt(2.0 ** (1.0 / beta) - 1.0))
        ratio = st["A"] / max(STAR_MASK_K * sigma, 1e-12)
        r = alpha * np.sqrt(ratio ** (1.0 / beta) - 1.0) if ratio > 1 else 0.0
        r = max(r, fwhm)
        c, y = siril_to_array(st["X"], st["Y"], H)
        cv2.circle(mask, (int(round(c * 16)), int(round(y * 16))), int(round(r * 16)), 1, -1, lineType=cv2.LINE_8, shift=4)
        fwhms.append(fwhm)
        radii.append(r)
        centres.append((c, y))
    # every saturated star is a star: Siril's findstar leaves out some of the brightest (its Moffat fit fails on the clipped
    # plateau - M 81 2026-11-23: the field's brightest star by M 82 was not listed, so neither the join nor the stars' tool took
    # it and ImageMM's restoration kept the data's purple chromatic halo)
    added = saturated_stars_missing(arr, centres, sigma)
    for c, y, r in added:
        cv2.circle(mask, (int(round(c * 16)), int(round(y * 16))), int(round(r * 16)), 1, -1, lineType=cv2.LINE_8, shift=4)
        radii.append(r)
        centres.append((c, y))
    m = mask.astype(np.float32)
    if fwhms:
        m = np.clip(cv2.GaussianBlur(m, (0, 0), float(np.median(fwhms)) / 2.3548), 0.0, 1.0)
    info = {"stars": len(fwhms) + len(added), "saturated_added": len(added), "sky_sigma": round(float(sigma), 7), "k": STAR_MASK_K,
            "coverage": round(float(m.mean()), 4),
            "fwhm_median": round(float(np.median(fwhms)), 2) if fwhms else None,
            "radius_median": round(float(np.median(radii)), 2) if radii else None, "radius_max": round(float(max(radii)), 1) if radii else None,
            "_stars": [(float(c), float(y), float(r)) for (c, y), r in zip(centres, radii)], "_disc": mask.astype(bool),
            "_smooth": float(np.median(fwhms)) / 2.3548 if fwhms else 0.0}
    return m, info


SAT_CORE_LEVEL = 0.98     # a pixel at this fraction of its channel's maximum is clipped (the stack's saturated cores)
SAT_STAR_FALLOFF = 0.1    # a star's light at 3 x its core radius + 6 px is under this fraction of the light just outside its core;
                          # a galaxy nucleus' is not (M 81's: 0.4)


def saturated_stars_missing(arr: np.ndarray, centres: list, sigma: float, r_max: float = 120.0) -> list[tuple[float, float, float]]:
    """(column, row, footprint radius) of each saturated core of ``arr`` (C, H, W; any channel at ``SAT_CORE_LEVEL`` of its maximum,
    3 px or more) that no star of ``centres`` covers and whose light falls like a star's (``SAT_STAR_FALLOFF``, so a clipped galaxy
    nucleus is not taken for one).  The footprint radius is where the green ring medians come down to ``STAR_MASK_K`` x the sky noise
    ``sigma`` above the local sky (the median at 60-80 px beyond the core) - the listed stars' rule, measured instead of fitted."""
    from scipy import ndimage as _nd
    C, H, W = arr.shape
    g = arr[1 if C > 1 else 0].astype(np.float32)
    sat = np.zeros((H, W), bool)
    for c in range(C):
        top = float(np.nanmax(arr[c]))
        if top > 0:
            sat |= np.nan_to_num(arr[c]) >= SAT_CORE_LEVEL * top
    lab, n = _nd.label(sat)
    if not n:
        return []
    sizes = _nd.sum(sat, lab, range(1, n + 1))
    coms = _nd.center_of_mass(sat, lab, range(1, n + 1))
    pts = np.array(centres, np.float64).reshape(-1, 2)
    out = []
    for (cy, cx), size in zip(coms, sizes):
        if size < 3:
            continue
        rc = float(np.sqrt(size / np.pi))
        if len(pts) and float(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy).min()) <= rc + 4.0:
            continue                                                     # findstar has it
        R = int(rc + r_max) + 1                                         # the profile out to r_max, the sky ring inside it
        x0, x1, y0, y1 = max(0, int(cx) - R), min(W, int(cx) + R + 1), max(0, int(cy) - R), min(H, int(cy) + R + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        rb = np.rint(np.hypot(xx - cx, yy - cy)).astype(int)
        w = g[y0:y1, x0:x1]
        ring = lambda a, b: float(np.median(w[(rb >= a) & (rb < b)])) if ((rb >= a) & (rb < b)).any() else np.nan
        sky = ring(int(rc) + 60, int(rc) + 80)
        near, far = ring(int(rc) + 1, int(rc) + 3) - sky, ring(int(3 * rc + 6), int(3 * rc + 8)) - sky
        if not (np.isfinite(near) and np.isfinite(far)) or near <= 0 or far > SAT_STAR_FALLOFF * near:
            continue                                                     # not a star's fall-off: a nucleus
        r = rc + 1.0
        for k in range(int(rc) + 1, int(r_max) + 1):
            v = ring(k, k + 1)
            if np.isfinite(v) and v - sky < STAR_MASK_K * sigma:
                r = float(k)
                break
        else:
            r = float(r_max)
        out.append((float(cx), float(cy), max(r, rc + 1.0)))
    return out


JOIN_SE = 3.0             # a star's region ends where the two images' band median agrees within this many standard errors ...
JOIN_RINGS = 3            # ... over a band of this many 1 px rings at least,
JOIN_BAND = 0.25          # ... or this fraction of the radius (a wing's deficit is coherent over the annulus: 1 px rings each under
                          # 3 standard errors left a -0.1 to -0.17 sky-sigma ring that the stretch shows)
JOIN_MAX_R = 120          # px: the furthest a star's region is followed (the PSF's measured wing reaches 80 px, its halo 110)


JOIN_BG_BLOCK = 64        # px: the cells the two images' background difference is measured in (sky pixels only)
JOIN_FINE_SIGMA = 5.0     # inside a star's region, a fine-scale difference beyond this x its own noise is data the base image lost


def background_difference(d: np.ndarray, sources: np.ndarray, block: int = JOIN_BG_BLOCK) -> np.ndarray:
    """(C, H, W) the smooth background difference of two renditions, ``d`` = one - the other: per ``block`` px cell and channel the median
    of ``d`` over the cell's pixels outside ``sources`` (cells without enough such pixels take their neighbours'), bilinear between the
    cells' centres.  ImageMM's sky and the stack's differ by a smooth offset after the photometric match (NGC 1499: +0.17 / +0.05 /
    +0.24 x 1e-3 in R / G / B, 0.3 sky sigma) - stars taken from the stack sat on the stack's sky, tinted discs after the stretch."""
    C, H, W = d.shape
    gy, gx = max(1, H // block), max(1, W // block)
    out = np.zeros((C, gy, gx), np.float32)
    ok = np.zeros((gy, gx), bool)
    for i in range(gy):
        for j in range(gx):
            ys, xs = slice(i * H // gy, (i + 1) * H // gy), slice(j * W // gx, (j + 1) * W // gx)
            free = ~sources[ys, xs]
            if free.sum() >= 0.1 * free.size:
                ok[i, j] = True
                for c in range(C):
                    out[c, i, j] = float(np.median(d[c, ys, xs][free]))
    if not ok.any():
        return np.zeros_like(d)
    if not ok.all():
        from scipy.ndimage import distance_transform_edt
        idx = distance_transform_edt(~ok, return_distances=False, return_indices=True)
        out = out[:, idx[0], idx[1]]
    return np.stack([cv2.resize(out[c], (W, H), interpolation=cv2.INTER_LINEAR) for c in range(C)])


def join_stars(base: np.ndarray, other: np.ndarray, footprint: np.ndarray, stars: list, disc: np.ndarray,
               smooth: float, of_itself: bool = False) -> tuple[np.ndarray, np.ndarray, dict]:
    """``base`` (C, H, W) with the stars of ``other`` - two renditions of one image, one deconvolved and one not: (the joined image, the
    stars' full-weight mask, the record).

    A deconvolution moves each star's blurred wing into its core, out to the PSF's reach.  Joined at the stars' footprints alone
    (``star_footprint_mask``: where the Moffat fitted to the stack falls to the sky noise) the core came from one image and the wing's
    light was missing from the other - a blurred disc in a dark annulus round every star after the stretch, deepest round the
    brightest (NGC 1499 2026-11-03, ImageMM's objects with the stack's stars: (ImageMM - stack) at the footprint's edge -0.43 / -0.70 /
    -0.94 sky sigma for footprints of 3-5 / 5-8 / 8-15 px, still -0.1 sigma at 2.5 x; xi Per a step from the stack's halo to ImageMM's at
    38 px: a ring of lumps after the star removal and the stretch).  Taken whole out to the wing's reach, the other image's sky came with
    the star - its noise (the stack's 1.5-2 x ImageMM's in R and B) and its level - purple discs round the stars.  So, with
    d = other - base - B (B: ``background_difference``, the two images' smooth sky offset):

    * inside each footprint (the star dominates) the other image whole: base + d;
    * beyond it, out to where the images agree about the star (``JOIN_SE`` standard errors of the channels' summed d over a band of
      rings ``JOIN_BAND`` x the radius wide, ``JOIN_RINGS`` px at least - a wing's deficit is coherent round the annulus, which 1 px
      rings each under 3 standard errors missed at -0.1 sky sigma; at most ``JOIN_MAX_R``), only the star's smooth wing: d low-passed
      over the median star's sigma x 2, normalised over the pixels outside the footprints (a core's light must not be smeared out), so
      the base image's own sky texture and fine structure stay;
    * there, where the two differ at a fine scale by more than ``JOIN_FINE_SIGMA`` x that difference's noise (the base image lost data:
      a neighbour swallowed by a saturated star's no-data zone in ImageMM, a dark gap between the two after the smooth wing), the other
      image whole, 2 px round.

    ``of_itself``: ``other`` is a tool's sharpening of ``base`` itself (``_deconvolve_region``: BlurXTerminator / GraXpert run on the
    whole image, kept for one region).  Nothing was lost, so no "other image whole" patches - their fine-scale difference is the
    very sharpening the wing zone must not take - the zone ends where every channel agrees, not their sum - and a star's wing change
    is its azimuthal profile: per channel the median of d
    over each 1 px ring (the star's halo moved into its core is coherent round the star, the sharpening of the structure under it
    is not).  The Gaussian low-pass smeared the dip just outside each footprint (M 81 2026-11-23: stars +4.3 % against BXT's own
    +2.1 %)."""
    C, H, W = base.shape
    d0 = (other - base).astype(np.float32)
    # (the background is measured clear of the stars' wings: 3 x each footprint's radius - cells holding a bright star's halo took
    # its wing into the "background" and the join subtracted it again, xi Per 0.0003-0.0005 under the stack throughout)
    halo = disc.astype(np.uint8).copy()
    for cx, cy, r0 in stars:
        cv2.circle(halo, (int(round(cx)), int(round(cy))), int(round(min(JOIN_MAX_R, 3.0 * r0))), 1, -1)
    B = background_difference(d0, halo > 0)
    d = d0 - B
    ds = d.sum(0)
    sky_ = halo == 0
    dv = ds[sky_][:: max(1, int(sky_.sum()) // 2_000_000)]
    sd = 1.4826 * float(np.median(np.abs(dv - np.median(dv)))) if dv.size else 0.0
    sdc = None
    if of_itself:
        # (per channel: a tool that equalises the channels' PSFs takes the stack's magenta halo - R and B wider than G - out of every
        # star, a change whose channel sum is ~0; judged on the sum, the zone ended inside the halo and left a magenta ring, M 81)
        sdc = []
        for c in range(C):
            v = d[c][sky_][:: max(1, int(sky_.sum()) // 2_000_000)]
            sdc.append(1.4826 * float(np.median(np.abs(v - np.median(v)))) if v.size else 0.0)
    out = disc.astype(np.uint8).copy()
    ext = []
    radial = np.zeros_like(d) if of_itself else None
    for cx, cy, r0 in sorted(stars, key=lambda t: -t[2]):
        h = int(min(JOIN_MAX_R, max(4.0 * r0 + 8.0, r0 + 12.0)))
        x0, x1, y0, y1 = max(0, int(cx) - h), min(W, int(cx) + h + 1), max(0, int(cy) - h), min(H, int(cy) + h + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        rb = np.rint(np.hypot(xx - cx, yy - cy)).astype(int)
        use = ~(disc[y0:y1, x0:x1] & ~(rb <= r0 + 1.0))
        dw = ds[y0:y1, x0:x1]
        r_end = None
        for k in range(int(np.ceil(r0)) + 1, h + 1):
            wb = max(JOIN_RINGS, int(round(JOIN_BAND * k)))
            sel = (rb >= k) & (rb < k + wb) & use
            n = int(sel.sum())
            if n < 8 * wb:
                continue
            if sdc is not None:
                agree = all(abs(float(np.median(d[c, y0:y1, x0:x1][sel]))) <= JOIN_SE * 1.2533 * sdc[c] / np.sqrt(n) for c in range(C))
            else:
                agree = abs(float(np.median(dw[sel]))) <= JOIN_SE * 1.2533 * sd / np.sqrt(n)
            if agree:
                r_end = k
                break
        r_end = float(h) if r_end is None else max(float(r_end), r0)
        if r_end > r0:
            cv2.circle(out, (int(round(cx * 16)), int(round(cy * 16))), int(round(r_end * 16)), 1, -1, lineType=cv2.LINE_8, shift=4)
        ext.append(r_end / max(r0, 1e-6))
        if of_itself:
            # (accumulated, brightest first: each star's profile is fitted to what the brighter stars' profiles left unexplained - a
            # brightest-wins overlap gave a fainter neighbour inside a bright star's zone no profile of its own: a magenta ring, M 81)
            ke = int(np.ceil(r_end)) + 2
            zone = rb <= ke
            if zone.any():
                inr = (rb <= ke) & use
                kr = rb[inr]
                ring = np.arange(ke + 1)
                for c in range(C):
                    v = (d[c, y0:y1, x0:x1] - radial[c, y0:y1, x0:x1])[inr]
                    o = np.lexsort((v, kr))
                    ks, vs = kr[o], v[o]
                    a, b = np.searchsorted(ks, ring, "left"), np.searchsorted(ks, ring, "right")
                    has = b > a
                    mid = np.where(has, 0.5 * (vs[np.minimum((a + b - 1) // 2, len(vs) - 1)] + vs[np.minimum((a + b) // 2, len(vs) - 1)]), np.nan) \
                        if len(vs) else np.full(ke + 1, np.nan)
                    prof = np.asarray(mid, np.float32)
                    for k in range(ke + 1):                                 # (a ring without usable pixels takes the one inside it)
                        if not np.isfinite(prof[k]):
                            prof[k] = prof[k - 1] if k else 0.0
                    if ke >= 2:
                        prof[1:-1] = (prof[:-2] + prof[1:-1] + prof[2:]) / 3.0
                    radial[c, y0:y1, x0:x1][zone] += prof[np.minimum(rb[zone], ke)]
    wing = out.astype(np.float32)
    if smooth > 0:
        wing = np.clip(cv2.GaussianBlur(wing, (0, 0), smooth), 0.0, 1.0)
    lp = max(2.0 * smooth, 1.0)
    keep = (~disc).astype(np.float32)
    nrm = np.maximum(cv2.GaussianBlur(keep, (0, 0), lp), 1e-6)
    low = radial if of_itself else np.stack([cv2.GaussianBlur(d[c] * keep, (0, 0), lp) / nrm for c in range(C)])
    # (where the two differ at a fine scale beyond the noise inside a star's region, the base image lost data there - a neighbour swallowed
    # by a saturated star's no-data zone, the zone's clipped specks - which a smooth wing cannot carry: a dark gap between a bright
    # star and its neighbour.  There the other image whole too; elsewhere the base image's texture and sharpening stay)
    fine = (d - np.stack([cv2.GaussianBlur(d[c], (0, 0), lp) for c in range(C)])).sum(0)
    fv = fine[sky_][:: max(1, int(sky_.sum()) // 2_000_000)]
    fs = 1.4826 * float(np.median(np.abs(fv - np.median(fv)))) if fv.size else 0.0
    lost = (np.abs(fine) > JOIN_FINE_SIGMA * fs) & (wing > 0) if (fs > 0 and not of_itself) else np.zeros_like(disc)
    lost = cv2.dilate(lost.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
    if smooth > 0:
        lost = np.clip(cv2.GaussianBlur(lost, (0, 0), smooth), 0.0, 1.0)
    f = np.maximum(np.clip(footprint, 0.0, 1.0), lost * wing)[None]
    joined = base + f * d + (1.0 - f) * wing[None] * low
    info = {"join": ("footprint whole, the wing's azimuthal profile to where the images agree" if of_itself else
                     "footprint whole, smooth wing to where the images agree, on the base image's sky"),
            "difference_sky_sigma": round(sd, 7), "wing_coverage": round(float(wing.mean()), 4),
            "background_offset_median": [round(float(np.median(B[c])), 7) for c in range(C)],
            "extension_median": round(float(np.median(ext)), 2) if ext else None, "extension_max": round(float(max(ext)), 2) if ext else None,
            "se": JOIN_SE, "band": JOIN_BAND, "lowpass_sigma": round(lp, 2), "lost_px": int((lost > 0.5).sum())}
    return joined.astype(np.float32), np.maximum(f[0], wing), info


# The star pass' photometric gate.  A deconvolution may move a star's light inward -- that is its whole job -- but it
# may not delete it; a denoiser has no business with it at all.  Each star's light is its aperture sum above its own
# local sky, the aperture and annulus scaled by the image's own measured star FWHM (aperture photometry's total-flux
# aperture, GUARD_APER_FWHM x FWHM).  The gate measures and records; it never hands pixels back from another image.
GUARD_APER_FWHM = 3.0                           # total-flux aperture radius in FWHM
GUARD_SKY_APER = (2.0, 3.0)                     # local sky annulus, in aperture radii
GUARD_TOL = 0.10                                # a tenth of the star's light, in either direction
GUARD_NSIG = 30.0                               # only stars the sky could not be mistaken for
DENOISE_DESCALATION = 3                           # extra runs of the linear denoiser, at most, when the stars it leaves are
                                                  # dimmer than GUARD_TOL allows: the ladder from the requested strength to 0
                                                  # in this many steps, so a frame that cannot be denoised without eating its
                                                  # stars costs a bounded amount of time and is then left alone, every attempt recorded


def star_flux_guard(arr: np.ndarray, ref: np.ndarray, tol: float = GUARD_TOL, nsig: float = GUARD_NSIG,
                    align: bool = True) -> tuple[np.ndarray, dict]:
    """(``arr`` unchanged, the photometry record): each isolated star's light in ``arr`` against ``ref``.

    A star's light is its aperture sum (r = GUARD_APER_FWHM x the star FWHM measured on ``ref``) above its *own* sky (the median of
    the GUARD_SKY_APER annulus), in both images -- a sum, not medians: a deconvolution that moves light inward must read 1.00.
    A star is counted refused when its light has moved by more than ``tol``, or one channel alone by twice that; when the
    population median is itself outside ``tol``, ``mode`` is "population" (the tool does it to every star).

    ``align`` scales the reference by the two images' sky medians first, legitimate only when nothing between them added a
    pedestal; with ``align=False`` the arrays must already share photometric units."""
    from scipy.ndimage import maximum_filter
    from .lab import metrics as MX

    C, H, W = arr.shape
    if ref.shape != arr.shape:
        raise RuntimeError(f"star flux guard: reference {ref.shape} does not match the image {arr.shape}")
    a = np.asarray(arr, np.float32)
    b = np.asarray(ref, np.float32)
    kb = (np.array([float(np.median(a[c])) / v if v > 1e-9 else 1.0
                    for c, v in enumerate(np.median(b, axis=(1, 2)))], np.float32) if align else np.ones(C, np.float32))
    b = (b * kb[:, None, None]).astype(np.float32)
    info: dict = {"tolerance": tol, "align": bool(align), "scale": [round(float(v), 4) for v in kb]}
    try:
        fwhm = float(MX.star_fwhm(np.ascontiguousarray(np.moveaxis(b, 0, -1)), max(1.0, float(b.max()))))   # saturation: 1.0 on normalised data
    except Exception:                                            # noqa: BLE001
        fwhm = float("nan")
    if not (np.isfinite(fwhm) and fwhm > 0):
        info.update(stars=0, note="the star FWHM could not be measured: no photometry")
        return arr, info
    r_ap = max(2.0, GUARD_APER_FWHM * fwhm)
    s_in, s_out = GUARD_SKY_APER[0] * r_ap, GUARD_SKY_APER[1] * r_ap
    R = int(np.ceil(s_out)) + 1
    info.update(fwhm=round(fwhm, 2), aperture=round(r_ap, 1), sky_annulus=[round(s_in, 1), round(s_out, 1)])
    lum = finish.luminance(b)
    sigma = max(finish.lower_half_sigma(finish.sample(lum)), 1e-9)
    win = max(3, int(round(2 * r_ap)) | 1)
    peaks = (lum == maximum_filter(lum, size=win)) & (lum > np.median(lum) + nsig * sigma)
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
    r = np.hypot(xx, yy)
    disc, ann = r <= r_ap, (r >= s_in) & (r <= s_out)
    iso = r <= s_out
    stars = []
    for y, x in zip(*np.nonzero(peaks)):
        y, x = int(y), int(x)
        if not (R < x < W - R and R < y < H - R):
            continue
        pw = peaks[y - R:y + R + 1, x - R:x + R + 1]
        if (pw & iso).sum() > 1:
            continue                                             # a neighbour inside the annulus would fill the aperture or the sky
        f_a = f_b = 0.0
        per = []
        for c in range(C):
            ca, cb = a[c][y - R:y + R + 1, x - R:x + R + 1], b[c][y - R:y + R + 1, x - R:x + R + 1]
            va = float((ca[disc] - np.median(ca[ann])).sum())
            vb = float((cb[disc] - np.median(cb[ann])).sum())
            if not (np.isfinite(va) and np.isfinite(vb)) or vb <= 0.0:
                per.append(None)
                continue
            per.append(va / vb)
            f_a, f_b = f_a + va, f_b + vb
        if f_b <= 0.0 or any(v is None for v in per):
            continue
        stars.append((x, y, f_a / f_b, max(abs(v - 1.0) for v in per)))
    info["stars"] = len(stars)
    if len(stars) < 8:
        info["note"] = "too few isolated stars to judge the restoration's photometry"
        return arr, info
    ratios = np.array([s_[2] for s_ in stars], np.float32)
    info.update(median=round(float(np.median(ratios)), 4), p10=round(float(np.percentile(ratios, 10)), 4),
                p90=round(float(np.percentile(ratios, 90)), 4))
    pop = abs(float(np.median(ratios)) - 1.0) > tol
    keep = [s_ for s_ in stars if pop or abs(s_[2] - 1.0) > tol or s_[3] > 2 * tol]
    info["refused"] = len(keep)
    info["mode"] = "population" if pop else "individual"
    info["worst"] = [[s_[0], s_[1], round(s_[2], 3)] for s_ in sorted(keep, key=lambda s_: abs(s_[2] - 1.0))[-5:]]
    return arr, info


TRAIL_CHANGED = 3.0      # a satellite repair: where the remover moved the luminance by more than this many sky sigmas ...
TRAIL_RING = (2, 8)      # ... judged against the original's pixels this far around it (px) ...
TRAIL_FLOOR_PCT = 10     # ... whose lower decile (less TRAIL_CHANGED standard errors of the repair's median) a trail's repair cannot go under


def keep_trail_repairs(before: np.ndarray, after: np.ndarray) -> tuple[np.ndarray, dict]:
    """Cosmic Clarity's satellite repairs, kept where they are trails.  Returns (image, record).

    A satellite trail only adds light, so its repair brings the pixels down to their surroundings, never below them.
    On M 42 (2026-11-04, ``--sat-mode full --sensitivity 0.1``) the remover took the nebula's long filaments for trails
    and filled them with a flat 0.0036 - 0.39 of the nebula around them - and every finish carried black streaks.  Each
    connected region the remover changed is compared with the original's ring around it: a repair whose median falls
    under the ring's lower decile by more than TRAIL_CHANGED standard errors removed structure, not a trail, and the
    original's pixels come back there (with a 1 px feathered edge)."""
    from scipy import ndimage as ndi

    b = np.asarray(before, np.float32)
    a = np.asarray(after, np.float32)
    lb, la = finish.luminance(b), finish.luminance(a)
    sigma = max(finish.lower_half_sigma(finish.sample(lb)), 1e-9)
    moved = np.abs(la - lb) > TRAIL_CHANGED * sigma
    lab, n = ndi.label(ndi.binary_dilation(moved, iterations=2))
    info: dict = {"regions": int(n), "kept": 0, "refused": 0, "refused_px": 0}
    if not n:
        return a, info
    refuse = np.zeros(lb.shape, bool)
    worst = []
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        y0, y1 = max(0, sl[0].start - TRAIL_RING[1]), min(lb.shape[0], sl[0].stop + TRAIL_RING[1])
        x0, x1 = max(0, sl[1].start - TRAIL_RING[1]), min(lb.shape[1], sl[1].stop + TRAIL_RING[1])
        comp = lab[y0:y1, x0:x1] == i
        core = comp & moved[y0:y1, x0:x1]                     # the pixels the remover moved (the region is dilated by 2 px)
        ring = ndi.binary_dilation(comp, iterations=TRAIL_RING[1]) & ~ndi.binary_dilation(comp, iterations=TRAIL_RING[0])
        ring &= lab[y0:y1, x0:x1] == 0
        if ring.sum() < 8:
            info["kept"] += 1
            continue
        # the repair's median against the ring's lower decile, within three standard errors of that median
        # (1.2533 sigma / sqrt(n)): a single pixel's 3 sigma let small false repairs through (26 px halved to 0.0063
        # in a 0.0087..0.0122 nebula)
        floor = float(np.percentile(lb[y0:y1, x0:x1][ring], TRAIL_FLOOR_PCT)) - TRAIL_CHANGED * 1.2533 * sigma / np.sqrt(core.sum())
        level = float(np.median(la[y0:y1, x0:x1][core]))
        if level < floor:
            refuse[y0:y1, x0:x1] |= comp
            info["refused"] += 1
            worst.append((round(float((level - floor) / sigma), 1), sl[0].start, sl[1].start, int(core.sum())))
        else:
            info["kept"] += 1
    if refuse.any():
        w = cv2.GaussianBlur(ndi.binary_dilation(refuse, iterations=1).astype(np.float32), (0, 0), 1.0)
        w = np.clip(w * 2.0, 0.0, 1.0)[None]
        a = (a * (1.0 - w) + b * w).astype(np.float32)
        info["refused_px"] = int(refuse.sum())
        info["refused_worst"] = [list(v) for v in sorted(worst)[:5]]            # (sigmas under the floor, y, x, px)
    return a, info


CONSERVE_NSIG = 5.0      # a star: a peak this many sky sigmas above its own sky on the reference
CONSERVE_EDGE = 1.0      # its region ends where its mean radial profile on the reference falls to this many sigmas ...
CONSERVE_MIN_R = 3.0     # ... and no nearer than this many FWHM (GUARD_APER_FWHM: the aperture that holds a star's whole light)
CONSERVE_MAX_R = 60      # ... and no further than this (px)
CONSERVE_CORE = 3.0      # the common star profile fades in from this many sigmas of the 1 px-smoothed luminance's noise ...
CONSERVE_FULL = 12.0     # ... to all of the pixel here (below, GraXpert's own pixel and the sky's colour noise stay)
CONSERVE_CORE_FWHM = 1.5  # the sharp (pixel-scale) correction: this many FWHM beyond a saturated plateau, fading over as many again
CONSERVE_SATURATED = 0.95  # a reference pixel this bright is the star's saturated plateau ...
CONSERVE_FLAT = 0.97       # ... and so is a star's flat top: its pixels within 3 % of its peak ...
CONSERVE_FLAT_SNR = 100.0  # ... where its contrast is this many sky sigmas (the noise below 1 % of it: a 3 % flatness means something) ...
CONSERVE_FLAT_EDGE = 0.5   # ... spanning the PSF's half-maximum disc, its edge falling below this fraction of it within one FWHM (a PSF's)
CONSERVE_PLATEAU_FILL = 0.7  # a star's saturated plateau is a disc: at least this fraction of the circle round its centroid through its farthest pixel ...
CONSERVE_PLATEAU_SHAPE = 3.0  # ... judged beyond this many FWHM (within it the PSF, a companion merged in, the noise make the shape) ...
CONSERVE_PLATEAU_R = 30      # ... and no larger than this radius (px, half CONSERVE_MAX_R: the star's wing has to fit in its region)
CONSERVE_PLATEAU_ELONG = 2.0  # ... and no more elongated than this (second-moment axis ratio, SExtractor's ELONGATION: ellipticity 0.5, looser than
                              # PSFEx's 0.3 sample cut because a companion merges into a saturated core - 1.38 on M 42; a filament 5.6)
CONSERVE_PLANE_LEVERAGE = 2.0   # the star's sky as a plane only where its value at the star is at most this times the constant's variance
CONSERVE_DIP_SIG = 3.0   # a dip below the star's sky is lifted beyond this many sigmas of the 1 px-smoothed noise
CONSERVE_MESH = 32        # px: the cells of the local noise map (SExtractor's background-RMS mesh, Bertin & Arnouts 1996)
CONSERVE_FALL_SE = 3.0    # a star's profile is still its own while it falls by this many standard errors of a ring mean over the next rings
CONSERVE_FALL_RINGS = 8   # ... looked ahead this many 1 px rings


def local_noise_map(img: np.ndarray, mesh: int = CONSERVE_MESH) -> np.ndarray:
    """Per-pixel noise sigma of a 2-D image, from its own pixel-scale residuals: each pixel minus the mean of its eight neighbours
    (std sqrt(9/8) sigma for white noise, unaffected by gradients and by structure broader than a pixel), the MAD of that residual
    per ``mesh`` x ``mesh`` cell, a 3 x 3 median over the cells and bilinear interpolation - SExtractor's background-RMS map
    (Bertin & Arnouts 1996, section 3) on a high-passed image.  A galaxy's bulge or a nebula carries several times the sky's
    photon noise: a single sky sigma made its noise peaks stars and its structure their halos."""
    from scipy.ndimage import median_filter
    a = np.ascontiguousarray(img, np.float32)
    H, W = a.shape
    k = np.full((3, 3), 1.0 / 8.0, np.float32)
    k[1, 1] = 0.0
    hp = np.abs(a - cv2.filter2D(a, -1, k, borderType=cv2.BORDER_REFLECT))
    hb, wb = max(1, H // mesh), max(1, W // mesh)
    cells = hp[:hb * mesh, :wb * mesh].reshape(hb, mesh, wb, mesh).transpose(0, 2, 1, 3).reshape(hb, wb, -1)
    m = 1.4826 * np.median(cells, axis=2) / np.sqrt(9.0 / 8.0)
    if min(hb, wb) >= 3:
        m = median_filter(m, size=3, mode="nearest")
    return cv2.resize(m.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)


def _annulus_plane(plane: np.ndarray, ann: np.ndarray, yy: np.ndarray, xx: np.ndarray, centred: bool = False) -> np.ndarray:
    """``plane``'s sky under a star: the least-squares plane a + b x + c y through its annulus pixels ``ann`` (three passes, rejecting
    beyond 3 MAD - a neighbour's light in the annulus), evaluated over the window; the median when the annulus is too small to fit.
    ``centred`` (``yy``, ``xx`` relative to the star): the plane only where its value at the star is determined - its variance
    there, n x0' (A'A)^-1 x0 times the constant's, at most CONSERVE_PLANE_LEVERAGE (1 for a whole annulus); otherwise the robust
    constant.  An annulus cut to a crescent by its neighbours' regions extrapolates its tilt to the centre, and each channel's
    noise and contamination tilted it its own way: a soft cluster star at Sh2-157's field edge had 22 % of its annulus, red's
    plane 5e-4 above the annulus median at the star against green's 2.8e-4 - 0.08 of red light over its 160 px, more than the
    star had - and was rebuilt cyan-green (2026-12-11)."""
    v = plane[ann].astype(np.float64)
    if v.size < 12:
        return np.full(plane.shape, float(np.median(v)) if v.size else 0.0, np.float32)
    A = np.c_[np.ones(v.size), xx[ann], yy[ann]].astype(np.float64)
    keep = np.ones(v.size, bool)
    coef = np.array([float(np.median(v)), 0.0, 0.0])
    for _ in range(3):
        if keep.sum() < 12:
            break
        coef = np.linalg.lstsq(A[keep], v[keep], rcond=None)[0]
        r = v - A @ coef
        mad = 1.4826 * float(np.median(np.abs(r[keep] - np.median(r[keep])))) + 1e-12
        keep = np.abs(r) < 3.0 * mad
    if centred and keep.sum() >= 3:
        Ak = A[keep]
        try:
            lev = float(keep.sum() * np.linalg.inv(Ak.T @ Ak)[0, 0])
        except np.linalg.LinAlgError:
            lev = np.inf
        if not lev <= CONSERVE_PLANE_LEVERAGE:
            return np.full(plane.shape, float(np.median(v[keep])), np.float32)
    return (coef[0] + coef[1] * xx + coef[2] * yy).astype(np.float32)


def _decompress_star(p: np.ndarray, p_e: float, light: float, wt: np.ndarray, core: np.ndarray):
    """GraXpert's star profile ``p`` (luminance above its sky) given back its lost ``light`` the way it was lost.  GraXpert
    subtracts its network's residual from log intensities, so a star loses light the more the brighter its pixel: the
    core most, the faint wing hardly at all (M 42 crop 2026-12-11: 0.14 of a star's light kept).  The inverse is a power
    law above the level ``p_e`` where the rebuild starts, ``p_e (p / p_e)^gamma`` (``p`` itself below), with ``gamma``
    the one that holds ``light`` (bisection; ``gamma < 1`` where GraXpert gained light).  Scaling the whole profile
    instead lifted the wing - and its noise - by the core's factor: a bright shoulder at 4-7 px, speckled, round every
    star, a dark ring inside it.  The exponent is ``gamma`` where the deconvolution reshapes the star, ``core`` = 1 (its
    PSF core, out from a saturated plateau), and falls to 1 - GraXpert's own halo - with ``core`` beyond: a bright star's
    halo stands well above ``p_e`` too, and lifted by the core's law it became a disc (M 42: x3 at 8-14 px)."""
    hi_ = p > p_e
    if not hi_.any() or light <= 0:
        return p
    lr = np.log(np.where(hi_, p, p_e) / p_e)
    total = lambda g: float((np.where(hi_, p_e * np.exp((1.0 + (g - 1.0) * core) * lr), p) * wt).sum())
    lo, hi = (1.0, 6.0) if total(1.0) < light else (0.3, 1.0)
    if total(hi) < light:
        lo = hi
    elif total(lo) > light:
        hi = lo
    else:
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if total(mid) < light else (lo, mid)
    g = 0.5 * (lo + hi)
    return np.where(hi_, p_e * np.exp((1.0 + (g - 1.0) * core) * lr), p).astype(np.float32)


def _saturated_star(base: np.ndarray, orig: np.ndarray, p_r: np.ndarray, cell: np.ndarray, wt: np.ndarray, d: np.ndarray,
                    r_sat: float, r_g: float, ceil: np.ndarray | None = None, own: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """A saturated star rebuilt as the reference's own profile moved inward: its light was clipped in the data, so it has no
    photometric meaning to conserve, and widening GraXpert's sharp star until the clipped light fitted below 1.0 undid the
    deconvolution exactly on the stars it shows most (M 42 2026-12-11: every bright star came out the stack's size).
    Outside a saturated plateau a star's profile is the PSF's wing, and deconvolution shrinks the plateau: BlurXTerminator
    renders M 42's saturated stars as the stack's profile moved 3.5-4 px inward (BXT(4) = ref(7.1), BXT(6) = ref(9.9),
    BXT(8) = ref(12)).  Each channel becomes the reference's azimuthal (ring median) profile above its sky plane ``p_r``
    (falling outward; rings at their pixels' mean radius ``d`` from the plateau's centroid, interpolated) read
    ``r_sat - r_g`` further out: the plateau shrinks from the reference's saturated radius ``r_sat`` to GraXpert's own
    ``r_g`` - the deconvolution's decision - and the wing keeps the star's shape and colour, nowhere above the reference's
    and with less light, ending at the region's edge.  GraXpert's own profile (a narrow core on a shelf), decompressed, left a dark moat between the
    two; scaled, a disc.  The star fades in with ``wt`` like every rebuild, and only adds: wherever GraXpert's own star
    ``orig`` is brighter it stays - its diffraction spikes and halo structure (a star GraXpert hardly changed came out an
    azimuthal average, mottled, its spikes gone).  The rings are the star's whole ``cell``: over its significant pixels
    alone, the outer rings held little but a neighbour's light.  ``ceil`` (the 1 px-smoothed reference, 1.0 on and next to its
    saturated plateau, where it bounds nothing): no pixel is raised
    above it - the sky under the star is a plane through its annulus, and on a nebula's gradient the plane stands above the
    dark side, which the rebuild filled up to it (M 42 2026-12-11: a disc 40 px across, brighter than the stack, round a
    saturated star on the nebula's edge).  Returns (image, the wing ``t`` per channel over the whole window)."""
    m = cell
    if not (wt > 0).any():
        return orig.copy(), np.zeros_like(orig)
    out = orig.copy()
    wing = np.zeros_like(orig)
    ri = np.rint(d).astype(np.int64)
    n = int(ri[m].max()) + 1
    cnt = np.bincount(ri[m], minlength=n)
    pop = cnt > 0                                     # rings with pixels (centred between pixels, ring 0 has none)
    cnt = cnt[pop]
    pos = (np.bincount(ri[m], d[m], minlength=n)[pop] / cnt).astype(np.float64)
    shift = max(r_sat - r_g, 0.0)
    order = np.argsort(ri[m], kind="stable")
    bounds = np.r_[0, np.cumsum(cnt)]
    u = np.ones_like(d) if own is None else own                      # where GraXpert's own pixels may stand
    for c in range(base.shape[0]):
        # ring MEDIANS: a neighbour inside the region fills a small part of a ring, and in a ring mean its light became a
        # bump that the falling envelope spread inward as a flat shelf - a disc round the star (M 42: a companion 15 px out)
        v = p_r[c][m][order]
        prof = np.array([np.median(v[bounds[k]:bounds[k + 1]]) for k in range(len(cnt))])
        prof = np.maximum.accumulate(np.maximum(prof, 0.0)[::-1])[::-1]  # falling outward
        # less its value at the region's edge, so it ends there continuously (a halo running past CONSERVE_MAX_R ended
        # in an arc)
        t = np.maximum(np.interp(d + shift, pos, prof, right=0.0) - prof[-1], 0.0)
        # on the reference's clipped plateau GraXpert's own shape is not information (clipped pixels have none): there the
        # star is the round profile alone - kept as max with GraXpert's, a plateau GraXpert drew as a 2:1 bar stayed a bar
        # and finished as a spiked blotch (M 81 2026-12-11).  GraXpert's pixels fade back in over a FWHM beyond it (switched
        # at the plateau's edge, the bar's ends outside it stood with a hole between), and never above the reference: a
        # deconvolution concentrates a star's light, it does not raise its wing over the stack's
        new = base[c] + wt * t
        o_c = orig[c] if ceil is None else np.minimum(orig[c], np.maximum(ceil[c], new))
        new = new + u * np.maximum(o_c - new, 0.0)
        if ceil is not None:
            new = np.minimum(new, np.maximum(ceil[c], orig[c]))
        out[c] = np.where(wt > 0, np.minimum(new, 1.0), orig[c])
        wing[c] = t
    return out, wing


def _fill_star_light(base: np.ndarray, so: np.ndarray, need: np.ndarray, p: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Water-filling of each channel's ``need`` onto profile ``p`` over ``m``: a pixel stops at 1.0 or, taking light away,
    at the sky ``so`` - what it cannot take spills to the next pixels of the profile."""
    out = base.copy()
    for c in range(base.shape[0]):
        pc = p[c] if p.ndim == 3 else p                               # one profile, or one per channel
        left, live = float(need[c]), m & (pc > 0)
        for _ in range(12):
            if abs(left) <= 1e-9 or not live.any():
                break
            w = np.where(live, pc, 0.0)
            new = out[c][live] + left * w[live] / w.sum()
            lim = np.minimum(new, 1.0) if left > 0 else np.maximum(new, so[c][live])
            left = float((new - lim).sum())
            out[c][live] = lim
            live &= (out[c] < 1.0) if left > 0 else (out[c] > so[c])
    return out


def _place_star_light(base: np.ndarray, so: np.ndarray, profile, m: np.ndarray, n_sat: int = 0) -> tuple[np.ndarray, float]:
    """``conserve_star_light``: a star's light (above its sky ``so``) put onto one profile in ``base`` over its pixels ``m``;
    returns (image, fraction of the restored light given up at saturation).  ``profile(k)`` -> (light per channel, profile
    summing to 1): GraXpert's own light at k = 0, the conserved light at k = 1, with GraXpert's profile decompressed to carry
    it (``_decompress_star``: the core takes what is restored, the halo goes back as it was taken out).

    One profile shape for every channel: a star is a point source with one spectrum and the optics' PSF is the same in the
    three channels, but GraXpert run on RGB sharpened each channel on its own (IC 434: blue pulled into the core 4.40 -> 5.76
    inside 2 px and 5.26 -> 1.25 at 2-4 px, green far less - a blue core in a green halo).  ``profile`` may give one profile
    per channel (C, H, W): the shape times the region's colour at each pixel, so a nebula knot under the star keeps its own
    colour.  Water-filled (_fill_star_light): what
    a pixel cannot hold above 1.0 spills outward, a saturated core.  That core may not grow beyond the reference's own
    (``n_sat`` saturated pixels of the star; 0: none) - a deconvolution never widens a star's clipped core - so past it the
    restored light is given up, every channel by one factor (the largest k that keeps the core within it, bisection): the
    star keeps its colour and its deconvolved shape.  BlurXTerminator does the same: its bright stars keep 0.43 of their
    light, the faint and mid ones all of it, with a white core about the stack's own plateau (M 42 2026-12-11: capped to a
    core of no pixel at all, a star saturated over 10 px came out a 1-2 px dot; the whole light scaled down by k, halo
    included, left a dark disc round a capped star on the nebula).  Widening the profile towards the stack's star until the
    light fitted put a broad, rimmed halo round every bright star (M 42 2026-12-11).  (A star saturated beyond the PSF
    core: ``_saturated_star``.)"""
    C = base.shape[0]
    kept = np.array([float((base[c][m] - so[c][m]).sum()) for c in range(C)])
    # the saturated core on the star's own pixels that were below 1.0 before (over the whole window a saturated
    # neighbour's core made every profile "exceed 1.0": M 42 2026-12-11, a flat grey disc)
    free = m & (base.max(0) < 1.0)
    core = lambda o: int(((o.max(0) >= 1.0 - 1e-6) & free).sum())

    def place(k):
        light, p = profile(k)
        return _fill_star_light(base, so, light - kept, p, m)
    out = place(1.0)
    if core(out) <= n_sat:
        return out, 0.0
    lo, hi = 0.0, 1.0
    for _ in range(16):
        k = 0.5 * (lo + hi)
        lo, hi = (k, hi) if core(place(k)) <= n_sat else (lo, k)
    return place(lo), 1.0 - lo


LUM_COLOUR_SIGMA = 1.5     # px: the Gaussian the data's colour is read through where the deconvolved luminance goes back into it


def deconvolve_luminance(rgb: np.ndarray, lum: np.ndarray, lum_dec: np.ndarray) -> np.ndarray:
    """An RGB image whose luminance is ``lum_dec`` (the deconvolution of ``lum``, ``rgb``'s luminance) and whose colour is
    ``rgb``'s: each channel takes the luminance's change in its share of the source's light above the background,
    ``(G(rgb_c) - bg_c) / (G(lum) - bg)`` (G: a LUM_COLOUR_SIGMA Gaussian), regularised by three sky sigmas in the sky's
    colour (the shares sum to one, so the luminance is ``lum_dec``); each channel's own detail finer than G scales with the
    light that stays there (LRGB ratio colour), so a star drawn in leaves no colour on its old footprint.  Deconvolution of the
    luminance only, the colour from the data, is LRGB practice (the colour noise not sharpened, nor any channel reshaped on
    its own); GraXpert, run on RGB, deconvolves each channel through its own log transform and its channels came out shaped
    apart - red cores in cyan rings round Sh2-157's cluster stars, olive rims, a cyan polygon on M 42's saturated double
    (2026-12-11).  Pixels a sharpened core takes above 1.0 in one channel are brought in with their colour
    (clip_preserving_colour)."""
    from scipy import ndimage as ndi
    from .imagemm_stage import clip_preserving_colour
    rgb = np.asarray(rgb, np.float32)
    C, H, W = rgb.shape
    lum_dec = np.nan_to_num(np.asarray(lum_dec, np.float32), nan=0.0, posinf=1.0, neginf=0.0)
    g = (lambda a: cv2.GaussianBlur(np.ascontiguousarray(a, np.float32), (0, 0), LUM_COLOUR_SIGMA)) if LUM_COLOUR_SIGMA > 0 else (lambda a: np.asarray(a, np.float32))
    # the shares are the colour of the source above its background - the light a deconvolution moves is the source's (with
    # the pedestal in them a star's moved light went back in the sky's colour: its core 5 % paler) - and the sky's colour
    # where the source is within the noise: each share regularised by three sky sigmas of the luminance in the sky's colour
    bg = np.stack([cv2.resize(ndi.median_filter(np.ascontiguousarray(rgb[c, ::8, ::8]), size=9), (W, H), interpolation=cv2.INTER_LINEAR)
                   for c in range(C)])
    bgl = np.maximum(finish.luminance(bg), 1e-9)
    sig = max(finish.lower_half_sigma(finish.sample(lum - finish.luminance(bg))), 1e-9)
    floor = 3.0 * sig / bgl                                          # the regulariser per unit of sky
    sig_l = np.maximum(g(lum) - bgl, 0.0) + 3.0 * sig
    # each channel's detail finer than G (``e``: the channel less its share of the luminance - colour noise, and the stack's
    # chromatic PSF, a red channel broader than the green) goes with the light that stays where it is: scaled by the change of
    # the smoothed light above the sky (the same regulariser; 1 where nothing changed, so the sky's colour noise is the data's).
    # Kept as it was, a star the deconvolution drew in to a few pixels left that detail on its old footprint - a red ring round
    # a green or negative core (Sh2-157's soft edge-of-field cluster stars 2026-12-11, FWHM 5-6 px drawn into 3 x 3)
    # Only ever shrunk (t <= 1): amplified, it multiplied single pixels' colour noise where the light crosses the background map -
    # t up to 20 round a bright knot on M 42 (173 over the frame), yellow and teal single pixels at 4 px from it (2026-12-11)
    t = np.minimum((np.maximum(g(lum_dec) - bgl, 0.0) + 3.0 * sig) / sig_l, 1.0)
    # the change down to the background goes in the source's colour, what a deconvolution takes below it (its undershoot
    # beside a sharpened edge) in the background's: taken in the source's, a bright red filament's flanks lost red below the
    # sky - teal specks along M 42's Huygens edges (2026-12-11, flank R/G 0.73 against the sky's 0.86)
    dl = lum_dec - lum
    d1 = np.maximum(lum_dec, np.minimum(lum, bgl)) - lum
    d2 = dl - d1
    # the shares normalised to a luminance of one: clamped per channel, channels on both sides of their background summed past it
    raw = np.stack([np.maximum(g(rgb[c]) - bg[c], 0.0) + floor * bg[c] for c in range(C)])
    shares = raw / np.maximum(finish.luminance(raw), 1e-12)
    out = []
    for c in range(C):
        e = rgb[c] - bg[c] - shares[c] * (lum - bgl)
        out.append(rgb[c] + shares[c] * d1 + (bg[c] / bgl) * d2 + e * (t - 1.0))
    out = np.stack(out).astype(np.float32)
    out, _ = clip_preserving_colour(np.maximum(out, 0.0))
    return np.asarray(out, np.float32)


def clipped_mask(img: np.ndarray, fwhm: float) -> np.ndarray:
    """The pixels clipped in ``img`` (C, H, W): at CONSERVE_SATURATED and above, and the flat tops of stars clipped below it.
    A stack of nights normalised to one another clips each star where its nights' scaled sensor limits put it, not at 1.0
    (M 81 four nights 2026-12-11: plateaus at 0.70-0.76 beside others at 1.0 - read as unsaturated, GraXpert's 2:1 bar of one
    of them was kept and finished as a spiked blotch).  The signature of a clip is a top a PSF cannot have: an unsaturated
    star has at most the four pixels round its centre within 3 % of its peak, a clipped one a flat disc as wide as the PSF's
    half maximum and more (CONSERVE_FLAT), with a PSF's edge round it (CONSERVE_FLAT_EDGE: a galaxy's bulge is flat at its
    top too, and falls over tens of pixels), measured only where the noise is under 1 % of the star (CONSERVE_FLAT_SNR)."""
    from scipy import ndimage as ndi
    lum = np.asarray(img, np.float32).max(0)
    out = lum >= CONSERVE_SATURATED
    sig = max(finish.lower_half_sigma(finish.sample(lum - cv2.medianBlur(np.ascontiguousarray(lum), 5))), 1e-9)
    win = conserve_window(fwhm)
    mx = ndi.maximum_filter(lum, size=win)
    top = (lum >= CONSERVE_FLAT * mx) & (mx - ndi.minimum_filter(lum, size=3 * win) > CONSERVE_FLAT_SNR * sig)
    lab, n = ndi.label(top)
    if not n:
        return out
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    H, W = lum.shape
    for k, sl in enumerate(ndi.find_objects(lab), 1):
        if sl is None or sizes[k] < np.pi * (0.5 * fwhm) ** 2:
            continue
        y0, y1 = max(0, sl[0].start - 3 * win), min(H, sl[0].stop + 3 * win)
        x0, x1 = max(0, sl[1].start - 3 * win), min(W, sl[1].stop + 3 * win)
        comp = lab[y0:y1, x0:x1] == k
        d = ndi.distance_transform_edt(~comp)
        ring = (d > fwhm) & (d <= fwhm + 1.5)
        w = lum[y0:y1, x0:x1]
        if ring.any() and float(np.median(w[ring])) < CONSERVE_FLAT_EDGE * float(w[comp].mean()):
            out[y0:y1, x0:x1] |= comp
    return out


def keep_clipped(out: np.ndarray, ref: np.ndarray, clipped: np.ndarray, win: int) -> tuple[np.ndarray, int]:
    """``ref`` kept on the ``clipped`` pixels and out to ``win`` px from them, fading to the deconvolution's ``out`` over ``win``
    more: a clipped pixel carries nothing a deconvolution can invert (the saturation mask of a likelihood deconvolution,
    Snyder, Hammoud & White 1993), and next to one the PSF's light is cut.  Returns (image, pixels kept whole)."""
    from scipy import ndimage as ndi
    if not clipped.any():
        return out, 0
    dist = ndi.distance_transform_edt(~clipped)
    wf = np.clip((2.0 * win - dist) / win, 0.0, 1.0).astype(np.float32)
    return (wf * ref + (1.0 - wf) * out).astype(np.float32), int((wf >= 1.0).sum())


def conserve_window(fwhm: float) -> int:
    """The star pass' window (px): twice the FWHM, odd, at least 3."""
    return max(3, int(round(2 * fwhm)) | 1)


def conserve_star_light(out: np.ndarray, ref: np.ndarray, fwhm: float) -> tuple[np.ndarray, dict]:
    """GraXpert's stellar deconvolution projected onto two constraints every deconvolution with a normalised PSF obeys: a
    star's light is conserved, and nothing around a star falls below its sky.  Returns (image, record).

    GraXpert runs its network on ``log(tile - min + 1e-5)`` and subtracts the network's residual there
    (graxpert/deconvolution.py), so a star's light changes by whatever the residual does in log space and the undershoot
    comes back through ``exp`` as a dip below the sky.  On IC 434 (2026-11-03) the stars kept 0.58 of their light on the
    stack (p10 0.39) and 0.90 (p10 0.54) on ImageMM's join, BXT on the same input 1.01; even at ``-strength 0`` faint stars
    gained 13 % and bright ones lost up to 70 %, per channel differently (green stars), with dark notches beside them.

    Per star (peaks of the reference over CONSERVE_NSIG; each pixel belongs to its nearest star within that star's
    radius, where its mean radial profile on the reference falls to CONSERVE_EDGE sigma, at least CONSERVE_MIN_R FWHM):
      * a coherent dip below the star's sky (1 px Gaussian, the reference's own dip allowed) is lifted back to it;
      * per channel, the light the star lost (or gained) - aperture sums above each image's own sky - goes back onto
        GraXpert's own star profile above CONSERVE_CORE sigma, so the sharpened shape stays and the noise is not
        scaled; a star GraXpert erased (no such pixel left) takes the reference's profile instead."""
    from scipy import ndimage as ndi

    C, H, W = out.shape
    o = np.asarray(out, np.float32).copy()
    r_ = np.asarray(ref, np.float32)
    lum = finish.luminance(r_)
    # the background: a robust plane first, then the 9-cell median of what is left - the median's reflected border on a
    # gradient is biased by half the window's rise (a 0.12 ramp: +13 sigma along two edges, read as a row of stars)
    # (the plane in full-resolution coordinates: resizing the 8x samples shifts them by 3.5 px, a bias on a ramp)
    small = lum[::8, ::8]
    sy, sx = (8.0 * np.mgrid[:small.shape[0], :small.shape[1]]).astype(np.float32)
    tilt = _annulus_plane(small, np.ones(small.shape, bool), sy, sx)
    a, bx = float(tilt[0, 0]), float(tilt[0, 1] - tilt[0, 0]) / 8.0 if small.shape[1] > 1 else 0.0
    by = float(tilt[1, 0] - tilt[0, 0]) / 8.0 if small.shape[0] > 1 else 0.0
    plane = (a + bx * np.arange(W, dtype=np.float32)[None, :] + by * np.arange(H, dtype=np.float32)[:, None]).astype(np.float32)
    bg = cv2.resize(ndi.median_filter(small - tilt, size=9), (W, H), interpolation=cv2.INTER_LINEAR) + plane
    res = lum - bg
    sigma = max(finish.lower_half_sigma(finish.sample(res)), 1e-9)
    # the noise where each star sits (local_noise_map): on a galaxy's bulge the photon noise is several times the sky's, and with the
    # sky's sigma its noise peaks were taken for stars and their light "conserved" into flat polygons (M 81 unlicensed 2026-12-11)
    smap = np.maximum(local_noise_map(lum), np.float32(sigma))
    sm = cv2.GaussianBlur(res, (0, 0), 1.0)
    win = conserve_window(fwhm)
    peaks = (sm == ndi.maximum_filter(sm, size=win)) & (sm > CONSERVE_NSIG * smap)
    pys, pxs = np.nonzero(peaks)
    # one star per saturated plateau: its flat top has several peaks on the smoothed residual (M 42: two 6 px apart, each
    # kept as a star of its own - a double core cut by a dark line where their regions met)
    # A saturated area that is not a disc, or too large for a star's region to hold its wing, is not a star's plateau: M 42's
    # nebula core (6246 px, 60 px from its centroid, fill 0.55) - its peaks were taken for saturated stars and every star beside
    # it took its pixels into its region, each rebuilt as a disc round the core (2026-12-11).  Its pixels stay GraXpert's.
    clip = clipped_mask(r_, fwhm)                            # the reference's clipped pixels
    plate, n_plate = ndi.label(clip)
    foreign = np.zeros((H, W), bool)                         # saturated pixels no star owns
    if n_plate:
        objs = ndi.find_objects(plate)
        stellar = np.zeros(n_plate + 1, bool)
        for k, sl in enumerate(objs, 1):
            yy, xx = np.nonzero(plate[sl] == k)
            rmax = float(np.hypot(yy - yy.mean(), xx - xx.mean()).max()) + 0.5          # + half a pixel: the pixels' own extent
            # (within a few FWHM the PSF decides the shape: M 42's companion merged into a saturated star's halo, 41 px at
            # fill 0.45, was refused and its exclusion zone swallowed the bright star's peak)
            ev = np.linalg.eigvalsh(np.cov(np.c_[yy, xx].T) + np.eye(2) / 12.0) if len(yy) > 2 else np.ones(2)   # + a pixel's own
            stellar[k] = rmax <= CONSERVE_PLATEAU_R and float(np.sqrt(ev[1] / ev[0])) <= CONSERVE_PLATEAU_ELONG and \
                (rmax <= CONSERVE_PLATEAU_SHAPE * fwhm or len(yy) >= CONSERVE_PLATEAU_FILL * np.pi * rmax ** 2)
        foreign = ~stellar[plate] & (plate > 0)
    # the peaks on its edge are its structure's (the smoothed residual peaks just outside a flat top): the rebuild painted
    # patches with straight colour edges on M 42's core wall.  Within a star window of it GraXpert's output stands
    near_foreign = ndi.binary_dilation(foreign, iterations=win) if foreign.any() else foreign
    if n_plate and len(pys):
        pl = plate[pys, pxs]
        keep_p = ~near_foreign[pys, pxs]
        for k in np.unique(pl[(pl > 0) & keep_p]):
            on = np.nonzero(pl == k)[0]
            if len(on) > 1:
                keep_p[on] = False
                keep_p[on[np.argmax(sm[pys[on], pxs[on]])]] = True
        pys, pxs = pys[keep_p], pxs[keep_p]
    info: dict = {"constraint": "star light conserved per channel; no dip below the star's sky", "stars": int(len(pys))}
    if foreign.any():
        info["saturated_areas_not_stars"] = int(len(np.unique(plate[foreign])))
    if not len(pys):
        return o, info
    # each star's radius from its mean radial profile on the reference: it ends where the profile falls to CONSERVE_EDGE local sigmas,
    # or where it stops falling - a star's azimuthal profile falls until its wing ends, while the structure it sits on (a bulge, a
    # nebula: brighter on one side) averages round it to a flat or rising profile.  Measured against the image's single sky sigma on
    # the profile alone, a star on M 81's bulge took the bulge out to 60 px for its own and the rebuild painted it over as a polygon.
    radii = np.empty(len(pys), np.float32)
    radii_c = np.empty(len(pys), np.float32)                       # ... widened to the deconvolution's change (the regions)
    profs: list[np.ndarray] = []
    rr = np.arange(CONSERVE_MAX_R + CONSERVE_FALL_RINGS + 1)
    dlum = finish.luminance(o) - lum                                  # what the deconvolution changed
    # the segmentation the change and the sky are read on: each pixel goes to its nearest peak, and none closer to a saturated
    # area that is no star than to the star (a 39 px region beside M 42's saturated double read the double's halo as its own
    # change and as its sky - a sky plane five times the star's, its light negative, the star left GraXpert's donut)
    pk_id = np.zeros((H, W), np.int32)
    pk_id[pys, pxs] = np.arange(1, len(pys) + 1)
    _, (iy_, ix_) = ndi.distance_transform_edt(pk_id == 0, return_indices=True)
    near_pk = pk_id[iy_, ix_] - 1
    del iy_, ix_
    dist_f = ndi.distance_transform_edt(~foreign).astype(np.float32) if foreign.any() else np.full((H, W), np.inf, np.float32)
    n_ring =np.maximum(2.0 * np.pi * np.maximum(rr, 0.5), 1.0)
    for i, (y, x) in enumerate(zip(pys, pxs)):
        R_ = CONSERVE_MAX_R + CONSERVE_FALL_RINGS
        y0, y1, x0, x1 = max(0, y - R_), min(H, y + R_ + 1), max(0, x - R_), min(W, x + R_ + 1)
        w = res[y0:y1, x0:x1]
        d = np.hypot(*np.mgrid[y0 - y:y1 - y, x0 - x:x1 - x]).astype(np.int32).ravel()
        cnt = np.bincount(d, minlength=len(rr) + 2)[:len(rr)]
        prof = np.bincount(d, w.ravel(), minlength=len(rr) + 2)[:len(rr)] / np.maximum(cnt, 1)
        sl = float(smap[y, x])
        ahead = np.array([prof[k + 1:k + 1 + CONSERVE_FALL_RINGS][cnt[k + 1:k + 1 + CONSERVE_FALL_RINGS] > 0].min()
                          if (cnt[k + 1:k + 1 + CONSERVE_FALL_RINGS] > 0).any() else prof[k] for k in range(CONSERVE_MAX_R + 1)])
        falling = prof[:CONSERVE_MAX_R + 1] - ahead > CONSERVE_FALL_SE * sl / np.sqrt(n_ring[:CONSERVE_MAX_R + 1])
        end = np.nonzero((prof[:CONSERVE_MAX_R + 1] < CONSERVE_EDGE * sl) | ~falling)[0]
        end = end[end >= 1]
        r_i = end[0] if len(end) else CONSERVE_MAX_R
        # ... and out past every ring the deconvolution changed: the aperture of a conservation has to hold all the light that was
        # moved.  On a bright nebula the star's profile meets the local noise early while GraXpert flattened its wing further out -
        # inside the region the wing was rebuilt, outside it GraXpert's flattened level stood: a disc with a step at its edge round
        # every saturated star on M 42 (2026-12-11).  The ring medians of the change (a neighbour's own change is a few pixels of a
        # ring), against the change far out (the window's outer rings), within their standard error (1.2533 sigma / sqrt(n),
        # sigma of a difference of two images: sqrt 2)
        own = ((near_pk[y0:y1, x0:x1] == i) & (dist_f[y0:y1, x0:x1] > np.hypot(*np.mgrid[y0 - y:y1 - y, x0 - x:x1 - x]))).ravel()
        dw, dv = dlum[y0:y1, x0:x1].ravel()[own], d[own]
        srt = np.argsort(dv, kind="stable")
        bounds = np.searchsorted(dv[srt], np.arange(len(rr) + 1))
        cnt_o = np.diff(bounds)
        dmed = np.array([float(np.median(dw[srt[bounds[k]:bounds[k + 1]]])) if cnt_o[k] else 0.0 for k in range(len(rr))])
        far = dmed[CONSERVE_MAX_R - CONSERVE_FALL_RINGS:][cnt_o[CONSERVE_MAX_R - CONSERVE_FALL_RINGS:] > 0]
        dmed -= float(np.median(far)) if len(far) else 0.0
        # the star's own change falls outward from it like its light (the same look-ahead test as its profile): a faint star in
        # a bright one's halo sees that halo's change as a level across its rings, and taking it for its own made dark
        # polygons and grey discs of the faint stars round M 42's saturated double
        ach = np.abs(dmed)
        se = CONSERVE_FALL_SE * 1.2533 * np.sqrt(2.0) * sl / np.sqrt(np.maximum(cnt_o, 1))
        ahead_c = np.array([ach[k + 1:k + 1 + CONSERVE_FALL_RINGS][cnt_o[k + 1:k + 1 + CONSERVE_FALL_RINGS] > 0].min()
                            if (cnt_o[k + 1:k + 1 + CONSERVE_FALL_RINGS] > 0).any() else ach[k] for k in range(CONSERVE_MAX_R + 1)])
        own_change = (cnt_o[:CONSERVE_MAX_R + 1] > 0) & (ach[:CONSERVE_MAX_R + 1] - ahead_c > se[:CONSERVE_MAX_R + 1])
        quiet = np.nonzero(~own_change[1:])[0]
        r_c = int(quiet[0]) + 1 if len(quiet) else CONSERVE_MAX_R
        radii[i] = float(np.clip(r_i, CONSERVE_MIN_R * fwhm, CONSERVE_MAX_R))
        radii_c[i] = float(np.clip(max(r_i, r_c), radii[i], CONSERVE_MAX_R))
        profs.append(prof)
    # deblending: a peak inside a brighter star's region is a star of its own only where it stands CONSERVE_NSIG local sigmas above
    # that star's own azimuthal profile at its distance (the prominence test of source deblending; SExtractor, Bertin & Arnouts 1996
    # section 3.4, on the multi-threshold contrast).  A bump of a saturated star's halo taken for a neighbour got a Voronoi cell
    # cut out of the star's region, and the rebuild left a straight-edged black wedge across the halo (M 42 2026-12-11).
    from scipy.spatial import cKDTree
    keep = np.ones(len(pys), bool)
    amp = sm[pys, pxs]
    tree = cKDTree(np.c_[pys, pxs])
    for j in np.argsort(-amp):
        for i in tree.query_ball_point((pys[j], pxs[j]), r=float(radii.max())):
            if i == j or not keep[i] or amp[i] <= amp[j]:
                continue
            dj = float(np.hypot(pys[j] - pys[i], pxs[j] - pxs[i]))
            if dj >= radii[i]:
                continue
            if amp[j] - profs[i][min(int(dj), len(profs[i]) - 1)] < CONSERVE_NSIG * float(smap[pys[j], pxs[j]]):
                keep[j] = False
                break
    if not keep.all():
        pys, pxs, radii, radii_c = pys[keep], pxs[keep], radii[keep], radii_c[keep]
        profs = [pf for pf, k in zip(profs, keep) if k]
        info["deblended_out"] = int((~keep).sum())
        info["stars"] = int(len(pys))
    radii = radii_c                                                     # the regions: as far as the deconvolution changed each star
    # each pixel belongs to the star whose light dominates it, within that star's radius: every star's model is its own
    # azimuthal profile above its value at its edge (the pedestal of a brighter neighbour's halo it sits in), the nearest
    # star breaking ties.  Assigned to the nearest star (Voronoi), a faint neighbour's cell took in the bright star's halo,
    # whose light was then rebuilt over the cell - a flat-edged grey polygon beside the star (M 42 2026-12-11)
    lab = np.full((H, W), -1, np.int32)
    best = np.full((H, W), -np.inf, np.float64)
    for i, (y, x) in enumerate(zip(pys, pxs)):
        R = int(np.ceil(radii[i]))
        y0, y1, x0, x1 = max(0, y - R), min(H, y + R + 1), max(0, x - R), min(W, x + R + 1)
        dd = np.hypot(*np.mgrid[y0 - y:y1 - y, x0 - x:x1 - x])
        pf = profs[i][:R + 2]
        model = np.maximum(np.interp(dd, np.arange(len(pf)), pf) - pf[min(R, len(pf) - 1)], 0.0) - 1e-12 * dd
        take = (dd <= radii[i]) & (model > best[y0:y1, x0:x1]) & ~near_foreign[y0:y1, x0:x1]
        best[y0:y1, x0:x1][take] = model[take]
        lab[y0:y1, x0:x1][take] = i
    o_s = np.stack([cv2.GaussianBlur(o[c], (0, 0), 1.0) for c in range(C)])
    r_s = np.stack([cv2.GaussianBlur(r_[c], (0, 0), 1.0) for c in range(C)])
    # the reference as the ceiling of a rebuilt wing - where it was not clipped (on a saturated plateau it is no bound on the light)
    ceil_r = np.where(cv2.dilate(clip.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)[None],
                      np.float32(1.0), r_s)
    lifted = moved = lost = capped = 0
    wings: list[tuple] = []                                          # the saturated stars' rebuilt wings (_saturated_star)
    ratios: list[float] = []
    for i, (y, x) in enumerate(zip(pys, pxs)):
        R = int(np.ceil(radii[i])) + 10
        y0, y1, x0, x1 = max(0, y - R), min(H, y + R + 1), max(0, x - R), min(W, x + R + 1)
        m = lab[y0:y1, x0:x1] == i
        d = np.hypot(*np.mgrid[y0 - y:y1 - y, x0 - x:x1 - x])
        clear = dist_f[y0:y1, x0:x1] > d                               # nearer the star than any saturated area no star owns
        ann = (d > radii[i] + 2) & (d <= radii[i] + 8) & (lab[y0:y1, x0:x1] < 0) & clear
        if ann.sum() < 12:
            ann = (d > radii[i] + 2) & (d <= radii[i] + 8) & clear
        if ann.sum() < 12:
            ann = (d > radii[i] + 2) & (d <= radii[i] + 8)
        oc, rc = o[:, y0:y1, x0:x1], r_[:, y0:y1, x0:x1]
        # the star's sky as a plane through its annulus, per channel (a robust least-squares plane, the local-background model of
        # aperture photometry on a sloped background): a scalar annulus median is right for a star's total light but not for its
        # profile - on a bulge or a nebula's edge the side towards the brighter structure sat above it, and that structure was
        # taken for the star's own light and rebuilt as a polygon of its Voronoi cell
        yy_, xx_ = np.mgrid[y0 - y:y1 - y, x0 - x:x1 - x].astype(np.float32)
        so = np.stack([_annulus_plane(oc[c], ann, yy_, xx_, True) for c in range(C)])
        sr = np.stack([_annulus_plane(rc[c], ann, yy_, xx_, True) for c in range(C)])
        # 1. no coherent dip below the sky that the reference does not have itself: lifted to within 3 sigma of the
        # 1 px-smoothed noise (lifted to the plane itself, the lower half of the sky's noise was cut off over the whole
        # region - a disc 2 sigma brighter than the sky round every bright star, M 42 2026-12-11)
        tol = CONSERVE_DIP_SIG * smap[y0:y1, x0:x1] / (2.0 * np.sqrt(np.pi))
        floor = np.minimum(so, r_s[:, y0:y1, x0:x1] - sr + so) - tol
        lift = np.maximum(floor - o_s[:, y0:y1, x0:x1], 0.0) * m
        if lift.any():
            lifted += int((lift.max(0) > 0).sum())
            oc += lift
        # 2. the light the star had, per channel, back on its own profile
        f_r = np.array([(rc[c][m] - sr[c][m]).sum() for c in range(C)])
        f_o = np.array([(oc[c][m] - so[c][m]).sum() for c in range(C)])
        if f_r.sum() <= 0:
            continue
        ratios.append(float(f_o.sum() / f_r.sum()))
        # where the star dominates: its significance on the 1 px Gaussian (noise / 2 sqrt(pi)), on either image (a star
        # GraXpert erased is still the reference's).  Weight 0 below CONSERVE_CORE, 1 from CONSERVE_FULL: the rebuild
        # fades in, so the sky's own noise and colour noise stay wherever the star is weak (a hard support left a grey,
        # colour-noise-free patch round Alnitak that the finishing turned into a speckled disc)
        sig_s = float(smap[y, x]) / (2.0 * np.sqrt(np.pi))           # the local noise (local_noise_map)
        prof = finish.luminance(oc) - finish.luminance(so)
        pr = finish.luminance(rc) - finish.luminance(sr)
        q = np.maximum(cv2.GaussianBlur(prof, (0, 0), 1.0), cv2.GaussianBlur(pr, (0, 0), 1.0)) / sig_s
        wt = np.clip((q - CONSERVE_CORE) / (CONSERVE_FULL - CONSERVE_CORE), 0.0, 1.0) * m
        if not wt.any():
            continue
        if not (m & (cv2.GaussianBlur(prof, (0, 0), 1.0) > CONSERVE_CORE * sig_s)).any():
            lost += 1
        # one profile for every channel: a star is a point source with one spectrum and the optics' PSF is the same in the
        # three channels, but GraXpert sharpens each channel on its own (IC 434: blue pulled into the core 4.40 -> 5.76
        # inside 2 px and 5.26 -> 1.25 at 2-4 px, green far less - a blue core in a green halo).  The shape is GraXpert's
        # luminance profile; light it cannot hold below saturation is given up by every channel alike (_place_star_light)
        orig = oc.copy()
        # the reference's star is saturated (_saturated_star): its own peak on its plateau, not a neighbour's plateau in its
        # region, and a plateau larger than the PSF's half-maximum disc (its area's equivalent radius).  Inside it the
        # clipping is at pixel scale, in the core the deconvolution reshapes anyway: rebuilt from the stack's profile, such a
        # star kept the stack's size (M 42: r50/r20/r5 3/4/6 px against BlurXTerminator's 2/3/4 - and 4/6/8 against 4/6/7
        # for a 3.7 px plateau) - it takes GraXpert's sharpened profile and is capped at saturation like the rest
        sat_px = m & clip[y0:y1, x0:x1]
        clipped = bool(sat_px.any()) and float(d[sat_px].min()) <= fwhm
        if clipped:
            sl_, _ = ndi.label(sat_px)
            own = sl_ == sl_.flat[int(np.argmin(np.where(sl_ > 0, d, np.inf)))]
            clipped = float(np.sqrt(own.sum() / np.pi)) > 0.5 * fwhm
        # a projection onto a constraint the star already meets changes nothing: an unsaturated star's light kept in every
        # channel to within the star pass' photometric tolerance (GUARD_TOL, the gate star_flux_guard applies to the same
        # deconvolution; a dip in it is lifted above all the same).  Rebuilt anyway - one colour on one profile - M 42's nebula knots, which GraXpert
        # had left as they were (light 1.01-1.02, peak contrast 1.00 against 1.8-13.5 for the stars it sharpened), came out
        # as patches with straight colour edges (2026-12-11).  (A saturated star's rebuild repairs its shape: GraXpert keeps
        # a clipped plateau's light and its polygon.)  Its shape kept too, in every channel: the share of each channel's light
        # inside its half-maximum disc within the same tolerance - GraXpert pulled one channel into the core and spread the others with
        # every channel's total kept, and Sh2-157's cluster stars came out red cores in cyan rings (2026-12-11)
        if not clipped and np.all(np.abs(f_o - f_r) <= GUARD_TOL * np.abs(f_r)):
            core_ = m & (d <= 0.5 * fwhm)                       # the half-maximum disc: half a star's light, where a reshaping shows
            c_o = np.array([(oc[c][core_] - so[c][core_]).sum() for c in range(C)]) / np.where(f_o != 0, f_o, 1.0)
            c_r = np.array([(rc[c][core_] - sr[c][core_]).sum() for c in range(C)]) / np.where(f_r != 0, f_r, 1.0)
            if np.all(np.abs(c_o - c_r) <= GUARD_TOL * np.abs(c_r)):
                continue
        # one profile and one base, sharp where the deconvolution reshapes the star - its PSF core, out from a saturated
        # plateau - and from 2 px Gaussians of the profile and of every channel beyond, by distance: in the halo GraXpert's
        # colour change is smooth and each channel's own fine-scale noise stays untouched (rebuilt from the pixels,
        # Alnitak's halo lost its colour noise: 27.5 -> 3.9 at 25-40 px); judged by significance, a bright halo's own
        # photon noise (several times the sky's) passed for structure.  The light is placed once on the blended profile:
        # two targets each holding the star's whole light, blended by radius, counted the core's light twice - a bright
        # shoulder at 4-7 px round every star, a dark ring inside it (M 42 2026-12-11)
        sat = m & clip[y0:y1, x0:x1]
        r_core = (float(d[sat].max()) if sat.any() else 0.0) + CONSERVE_CORE_FWHM * fwhm
        w_hf = np.clip((r_core + CONSERVE_CORE_FWHM * fwhm - d) / (CONSERVE_CORE_FWHM * fwhm), 0.0, 1.0)
        # the Gaussians over the star's own pixels only (normalised convolution, Knutsson & Westin 1993): a plain blur took a
        # neighbour's core light across the region's edge into the halo the base gives up - its colour then left as a dip (C 31
        # 2026-12-11: a red neighbour 17 px from a blue star, a red-only ring 4.5e-4 below the sky round it, cyan once stretched)
        mf = m.astype(np.float32)
        nm = cv2.GaussianBlur(mf, (0, 0), 2.0)
        g2 = lambda a: np.where(m, cv2.GaussianBlur(np.ascontiguousarray(a * mf, np.float32), (0, 0), 2.0) / np.maximum(nm, 1e-6), 0.0)
        scale = lambda a: w_hf * a + (1.0 - w_hf) * g2(a)
        base = np.stack([orig[c] - wt * scale(orig[c] - so[c]) for c in range(C)])     # the star's light taken out
        # the profile carries the light the base does not keep (where wt < 1 the base keeps that part of the star): sized
        # to the star's whole light, the profile was scaled down by that share on placement and the halo went back dimmer
        # than it was taken out - a dark disc round a star whose region lay on a bright nebula (M 42's core 2026-12-11)
        kept_l = float(finish.luminance(base - so)[m].sum())
        pg0 = np.where(wt > 0, np.maximum(scale(prof), 0.0), 0.0)
        pr_ = np.where(wt > 0, np.maximum(scale(pr), 0.0), 0.0) * wt
        if not (pg0 * wt).sum() > 0 and not pr_.sum() > 0:
            continue

        L_o, L_r = (float(finish.luminance(v[:, None, None])[0, 0]) for v in (f_o, f_r))
        # the region's colour per pixel, the reference's (each channel's share of its luminance above the star's sky, over the
        # star's own pixels; the data's colour, which no deconvolution of one channel reshaped), in the star's own colour where
        # it is within CONSERVE_CORE sigmas (the regulariser)
        k_reg = CONSERVE_CORE * sig_s
        fcol = f_r / L_r if L_r > 0 else np.ones(C)
        colour = np.stack([(g2(np.maximum(rc[c] - sr[c], 0.0)) + k_reg * fcol[c]) /
                           (g2(np.maximum(finish.luminance(rc) - finish.luminance(sr), 0.0)) + k_reg) for c in range(C)])

        def profile(k, f_r=f_r, pg0=pg0, pr_=pr_, wt=wt, w_hf=w_hf, kept_l=kept_l, sig_s=sig_s, L_o=L_o, L_r=L_r, colour=colour):
            # the luminance from GraXpert's (k = 0) to the conserved (k = 1), always in the reference's colour
            lum_k = L_o + k * (L_r - L_o)
            light = f_r * (lum_k / L_r if L_r > 0 else 1.0)
            carry = lum_k - kept_l
            pg = _decompress_star(pg0, CONSERVE_CORE * sig_s, carry, wt, w_hf) * wt
            if not pg.sum() > 0:                              # a star GraXpert erased takes the reference's profile
                pg = pr_
            # each channel on the profile in the colour the reference has at each pixel, its light the conserved light: one
            # colour over the whole region turned a pink nebula knot round two white stars grey (Sh2-157 2026-12-11, R/G 2.7 -> 1.6)
            pc = pg[None] * colour
            tot = pc.sum(axis=(1, 2))
            return light, np.where(tot[:, None, None] > 0, pc / np.where(tot > 0, tot, 1.0)[:, None, None], pg[None] / pg.sum())
        if clipped:
            # centred on the plateau's centroid: on a flat top the smoothed peak sits anywhere on it (a pixel off
            # widened the plateau's radius and the star by that pixel)
            sat_l, _ = ndi.label(sat)
            near = np.where(sat_l > 0, d, np.inf)
            sy, sx = np.nonzero(sat_l == sat_l.flat[int(np.argmin(near))])   # this star's own plateau
            d_s = np.hypot(np.arange(y1 - y0)[:, None] - sy.mean(), np.arange(x1 - x0)[None, :] - sx.mean())
            # GraXpert's own plateau round the same centre (its decision on how far the star shrinks)
            # (its size by area, the equivalent radius less the half pixel a pixel's centre stands in from its edge: by its farthest
            # pixel a plateau GraXpert drew as a 2:1 bar kept the stack's whole radius - M 81 2026-12-11)
            r_ref = float(d_s[sy, sx].max())
            gsat = m & (orig.max(0) >= CONSERVE_FLAT * float(rc.max(0)[sy, sx].min())) & (d_s <= r_ref)   # at this star's own clip
            r_g = max(float(np.sqrt(gsat.sum() / np.pi)) - 0.5, 0.0) if gsat.any() else 0.0
            target, wing = _saturated_star(base, orig, rc - sr, m, wt, d_s, r_ref, min(r_g, r_ref), ceil_r[:, y0:y1, x0:x1],
                                           np.clip((d_s - r_ref) / fwhm, 0.0, 1.0))
            t_s = 0.0
            wings.append((y0, y1, x0, x1, np.minimum(so + wing, ceil_r[:, y0:y1, x0:x1]), d_s <= radii[i]))
        else:
            target, t_s = _place_star_light(base, so, profile, m, int(sat_px.sum()))
        capped += t_s > 0
        oc[...] = np.minimum(target, 1.0)
        moved += 1
    # a saturated star's wing over its whole disc, not only over its own region: GraXpert flattened the wing everywhere, and in a
    # neighbour's region the neighbour's rebuild took it for sky - a straight-edged dark notch cut into the saturated star's halo
    # where the neighbour's region began (M 42's double south of the Trapezium 2026-12-11).  Only ever added, never above the
    # (1 px-smoothed) reference and never over a saturated area no star owns
    for y0, y1, x0, x1, floor, disc in wings:
        ow = o[:, y0:y1, x0:x1]
        put = disc & ~near_foreign[y0:y1, x0:x1]
        ow[...] = np.where(put, np.minimum(np.maximum(ow, floor), 1.0), ow)
    # a saturated area that is not a star's plateau keeps the reference's pixels: clipped pixels carry nothing a deconvolution
    # can invert (the saturation mask of a likelihood deconvolution, Snyder, Hammoud & White 1993), and GraXpert's log-space
    # network turned the clip of each channel into its own shape - M 42's merged saturated double (elongation 2.01, refused
    # as one star's plateau) came out a cyan polygon with a green dot beside it (2026-12-11).  Full weight out to the window
    # the star pass keeps its hands off (near_foreign), fading to GraXpert's over one more window.
    if foreign.any():
        o, info["saturated_area_px_kept"] = keep_clipped(o, r_, foreign, win)
    info.update(radius_median=round(float(np.median(radii)), 1), radius_max=round(float(radii.max()), 1), sky_sigma=float(f"{sigma:.3g}"),
                light_before_median=round(float(np.median(ratios)), 4) if ratios else None,
                light_before_p10=round(float(np.percentile(ratios, 10)), 4) if ratios else None,
                stars_corrected=moved, stars_restored_from_input=lost, dip_px_lifted=lifted,
                stars_capped_at_saturation=int(capped))
    return o, info


class Restorer:
    """The linear post-processing chain on ``stack.fits`` -> ``linear.fits`` (DESIGN section 4 "Restore")."""

    def __init__(self, session: str, meta: dict, stack_params: dict, p: dict, progress, checkpoint):
        self.session, self.meta, self.sp, self.p = session, meta, stack_params or {}, p
        self.steps = _Steps(7, progress, checkpoint)
        self.work = _p(session, "process", "restore")
        os.makedirs(self.work, exist_ok=True)
        # session.py may point the restore at another file with stack.fits' grid (ImageMM's imagemm.fits)
        self.source = str((meta or {}).get("restore_source") or "stack.fits")
        if not os.path.exists(_p(session, self.source)):
            self.source = "stack.fits"
        self.arr, self.header = fitsio.read_rgb(_p(session, self.source))
        flip = not export_mod.bottom_up(self.header)
        if flip:                                                     # one row order for everything downstream (Siril's)
            self.arr = np.ascontiguousarray(self.arr[:, ::-1])
            self.header["ROWORDER"] = "BOTTOM-UP"
        self.deconv = deconv_choice(self.sp)                         # (objects, stars)
        self._mask: np.ndarray | None = None
        self._join: tuple | None = None                               # (footprints, stars, discs, smooth) of the ImageMM join (_imagemm_region)
        self._psf_image: np.ndarray | None = None                     # the image whose blur the deconvolution undoes, when not self.arr
        self._flip = flip                                          # the row order the delivered image is in (Siril's)
        self._pre_deconv: np.ndarray | None = None                 # the image before the star pass touched it
        self._pre_denoise: np.ndarray | None = None                # the image before the denoiser touched it
        self._phot_scale = 1.0                                     # what the source was multiplied by to get here
        if self.source == "imagemm.fits" and self.deconv.count("imagemm") == 1:
            self._imagemm_region(flip)
        raw = float(np.nanmax(self.arr))                                # the peak before anything rescales it away
        self.arr, self.scale = normalise_scale(_sanitize(self.arr))
        self._phot_scale = float(self.arr.max()) / raw if raw > 0 else 1.0   # _sanitize and normalise_scale together,
        # measured rather than assumed: the stack window the star gate hands pixels back from has to be multiplied by
        # exactly this to share the delivered image's units (an HDR stack peaks above 1 and _sanitize divides it out)
        self.gpu = _device_gpu(self.sp)
        self.dual = _dual_band(meta, self.header)
        self.psf_corrected = False
        self.info: dict = {"spcc": None}
        self._snr: float | None = None
        self._guard_star_flux("restore")          # what ImageMM did to the stars, judged while the frames' units still hold

    def _stack_window(self, scale: float = 1.0) -> np.ndarray:
        """``stack.fits`` on the delivered image's grid: the window ImageMM was fed (its ``r`` and offset, Lanczos-resampled
        to the delivered size) in the delivered row order, finite.  Both the join and the star photometry gate read the
        frames' light through here, so they cannot disagree about what the stack carried.  ``scale`` is ``self.scale``
        (``normalise_scale``'s single factor) when the window has to be in the delivered image's units to be compared
        with it pixel for pixel; the join leaves it alone, as it sanitises the joined array as a whole."""
        stack, _ = fitsio.read_rgb(_p(self.session, "stack.fits"))
        r = int(self.meta.get("imagemm_r") or 1)
        ox, oy = (int(v) for v in (self.meta.get("imagemm_offset") or (0, 0)))
        C, H, W = self.arr.shape
        win = stack[:, oy:oy + H // r, ox:ox + W // r]
        if r > 1:
            win = np.stack([cv2.resize(win[c], (W, H), interpolation=cv2.INTER_LANCZOS4) for c in range(C)])
        if self._flip:
            win = win[:, ::-1]
        return np.nan_to_num((win * scale).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    def _imagemm_region(self, flip: bool) -> None:
        """ImageMM restores one region only: the other region is taken from stack.fits (the same window, Lanczos-resampled to ImageMM's r x grid;
        ImageMM's output is on the stack's per-pixel photometric scale, imagemm_stage.match_to_stack), joined through the stars' footprint mask
        measured on the stack.  The other region's tool then deconvolves it in ``deconvolve``."""
        s = self.steps
        t0 = time.time()
        region = "objects" if self.deconv[0] == "imagemm" else "stars"
        win = self._stack_window()                                    # stack.fits on this image's grid, sanitised
        # joined on their own values and sanitised once as a whole (by the caller): _sanitize rescales an image whose maximum is
        # in (1, 4] by that maximum, so sanitising each part on its own put them on different scales - an HDR stack peaks
        # above 1 (Sh2-131: 2.13; ImageMM's output <= 1) and every star came from a 2.13 x darker stack, a black disc in the sky
        if win.shape != self.arr.shape:
            raise RuntimeError(f"ImageMM ({region} only): stack.fits window {win.shape} does not match imagemm.fits {self.arr.shape}")
        img = np.nan_to_num(self.arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        m, info = star_footprint_mask(self.work, s, np.clip(win / max(float(win.max()), 1.0), 0.0, 1.0), self.header)
        stars_, disc_, smooth_ = info.pop("_stars", None), info.pop("_disc", None), info.pop("_smooth", 0.0)
        self._psf_image = win                                        # the other region's tool deconvolves the stack's blur
        if stars_ is not None and disc_ is not None:
            # each star with its whole wing, on the objects' image's sky (join_stars)
            base, other = (win, img) if region == "stars" else (img, win)
            self._join = (m, stars_, disc_, smooth_)
            self.arr, m, info["join"] = join_stars(base, other, m, stars_, disc_, smooth_)
            self._mask = m
        else:
            self._mask = m
            w = m if region == "stars" else 1.0 - m                  # where ImageMM's pixels are kept
            self.arr = (win + w[None] * (img - win)).astype(np.float32)
        s.add("deconvolution", "imagemm", seconds=time.time() - t0, region=region,
              note=f"ImageMM's {region}; the {'objects' if region == 'stars' else 'stars'} from stack.fits through the star mask", star_mask=info)

    def star_mask(self) -> np.ndarray:
        """The stars' footprint mask (``star_footprint_mask``), measured once, on the image before the deconvolution."""
        if self._mask is None:
            t0 = time.time()
            self._mask, info = star_footprint_mask(self.work, self.steps, self.arr, self.header)
            for k in ("_stars", "_disc", "_smooth"):
                info.pop(k, None)
            self.steps.add("deconvolution", "siril findstar (star mask)", seconds=time.time() - t0, **info)
        return self._mask

    # ---- plumbing
    def _file(self, arr: np.ndarray, name: str) -> str:
        path = os.path.join(self.work, name)
        _write_like(path, arr, self.header)
        return path

    def _out(self, name: str) -> str:
        return os.path.join(self.work, name)

    def _rc(self, product: str, arr: np.ndarray, tag: str, **params) -> tuple[np.ndarray, dict]:
        """One RC-Astro run on ``arr``; raises ToolUnavailable / ToolError for the caller's fallback."""
        s = self.steps
        src, dst = self._file(arr, f"{tag}_in.fits"), self._out(f"{tag}_out.fits")
        meta = tools.rcastro.run(product, src, dst, device=_device_gpu(self.sp), progress=s.sub,
                                 checkpoint=s.checkpoint, **params)
        return _sanitize(fitsio.read_rgb(dst)[0]), meta

    def _cc(self, mode: str, arr: np.ndarray, cli: list[str]) -> tuple[np.ndarray, dict]:
        """One Cosmic Clarity run on ``arr`` (siril-scripts' CosmicClarity_Native.py, ``tools.CosmicClarity``); raises ToolUnavailable / ToolError for the caller's fallback."""
        s = self.steps
        out, meta = tools.cosmic_clarity.run(mode, arr, cli, work=self.work, device=self.gpu, progress=s.sub, checkpoint=s.checkpoint)
        return _sanitize(out), meta

    def snr(self) -> float:
        """Per-pixel signal-to-noise of the object (``finish.object_snr``), measured once on the background-corrected stack: the strengths of BXT and the
        denoiser follow it (RC-Astro: sharpen less and denoise more on noisy data)."""
        if self._snr is None:
            e = finish.EDGE_CROP
            lum = finish.luminance(self.arr)
            self._snr = finish.object_snr(lum[e:-e, e:-e] if min(lum.shape) > 8 * e else lum)
            self.info["snr"] = round(self._snr, 2)
        return self._snr

    # ---- steps
    def satellite(self) -> None:
        """Cosmic Clarity satellite-trail removal on the stack (``satellite_removal``, off by default: the stack's sigma rejection removes trails when there are enough
        frames; the remover is for the trails that survive it).  The script's defaults: full colour, trail clipping on, sensitivity 0.1.
        """
        s = self.steps
        if not self.sp.get("satellite_removal"):
            return
        s.begin("Satellite trails")
        t0 = time.time()
        cli = ["--sat-mode", "full", "--sensitivity", "0.1"]
        try:
            before = self.arr
            fixed, meta = self._cc("satellite", self.arr, cli)
            self.arr, check = keep_trail_repairs(before, fixed)
            s.add("satellite", "cosmic clarity satellite", seconds=time.time() - t0, command=meta["command"], trails_detected=meta.get("trails_detected"),
                  backend=meta.get("backend"), device=meta.get("device"), repairs=check)
        except Cancelled:
            raise
        except (ToolUnavailable, ToolError) as e:
            s.add("satellite", "cosmic clarity satellite", "unavailable" if isinstance(e, ToolUnavailable) else "failed", time.time() - t0, note=str(e))

    def background(self) -> None:
        s, p = self.steps, self.p
        s.begin("Removing gradient")
        if not p["background"]:
            s.add("gradient", "none", "skipped", note="background=false")
            return
        method = p["bg_method"] if p["bg_method"] in ("poly", "rbf", "reference", "graxpert") else "auto"
        smoothing = float(p["bg_smoothing"])
        t0 = time.time()
        if method in ("auto", "reference"):
            # the calibrated sky survey (NSNS DR0.2, skyref.py): the gradient is what the survey's maps cannot explain, so emission that fills the field is kept
            try:
                if not _has_wcs(self.header):
                    raise ValueError("the stack has no plate solution")
                bg, info, refs = self._survey_gradient()
                bgm = np.moveaxis(bg, -1, 0).astype(np.float32)
                model_by = "skyref"
                # The survey says what is emission; the gradient is modelled by GraXpert's background extraction on the stack minus that
                # emission, so the tool sees sky and gradient and cannot take the nebula for background (on the stack itself it does wherever
                # the nebula fills the frame).  skyref's own smooth model stands when GraXpert cannot run.
                try:
                    E = np.moveaxis(skyref_mod.emission(refs, info, self.arr.shape[1:]), -1, 0)
                    # where the scaled survey over-predicts the image (a bright core it does not match) the residual holes far below the sky;
                    # GraXpert follows a hole as a broad dip, and subtracting it lifted the frame's middle (M 42 purple glow): rejected by fit's
                    # own sigma clip in the modeller's input only (skyref.floor_overprediction)
                    resid, info["overprediction"] = skyref_mod.floor_overprediction(self.arr - E, bgm)
                    off = float(max(0.0, -float(np.percentile(resid, 0.01)))) + 1e-4
                    src, dst = self._file((resid + off).astype(np.float32), "skyref_bge_in.fits"), self._out("skyref_bge_out.fits")
                    tools.graxpert.background_extraction(src, dst, smoothing=smoothing, correction="subtraction", gpu=self.gpu, progress=s.sub,
                                                         checkpoint=s.checkpoint)
                    bgm = ((resid + off) - fitsio.read_rgb(dst)[0]).astype(np.float32)
                    model_by = "graxpert on the stack minus the survey's emission"
                except Cancelled:
                    raise
                except (ToolUnavailable, ToolError) as e:
                    info["graxpert"] = f"unavailable ({str(e)[:120]}): skyref's own model"
                # what stays fixed to the sensor's rows and columns (an edge fall-off without a flat, wide row bands) in what the survey cannot
                # explain: GraXpert's smooth model does not follow a ramp a few hundred pixels wide at the frame's edge (skyref.line_profiles)
                E = np.moveaxis(skyref_mod.emission(refs, info, self.arr.shape[1:]), -1, 0)
                resid = np.moveaxis(self.arr - bgm - E, 0, -1)
                rows, cols, lines = skyref_mod.line_profiles(resid, skyref_mod._star_mask_simple(resid.mean(-1)))
                bgm = bgm + np.moveaxis(rows[:, None, :] + cols[None, :, :], -1, 0)
                del resid, E
                # the model's shape is removed and its mean - the sky pedestal - stays (GraXpert "subtract" and Siril subsky keep it too).  Subtracting
                # the whole model put the sky on 0 and _sanitize clipped its lower half (M 42 2026-10-24: 44 % of the values zeroed, the pixel noise
                # 1.72e-4 -> 1.01e-4); NXT then shifted every area by how much of it was clipped (blocks) and the stretch blew the nebula out
                flat = self.arr - bgm + bgm.mean(axis=(1, 2), keepdims=True)
                zero = skyref_mod.sky_zero_mask(info, flat.shape[1:])
                level = None
                if zero is not None and zero.sum() > 100:
                    off = np.array([float(np.median(flat[c][zero])) for c in range(3)], np.float32)
                    level = float(off.mean())
                    flat = flat - off[:, None, None] + np.float32(level)    # the sky's zero point where the survey sees the least emission, one level for the 3 channels
                clipped = float((flat < 0).mean())
                self.arr = _sanitize(flat)
                s.add("gradient", "sky survey reference (skyref)" + (" + graxpert" if model_by.startswith("graxpert") else ""), seconds=time.time() - t0,
                      method=info["method"], model=model_by, gradient_scale_px=info["gradient_scale_px"], coverage=info["coverage"], star_free=info.get("star_free"),
                      gradient_range=round(info["gradient_range"], 2), survey_coefficients=info["survey_coefficients"], credit=info["credit"],
                      star_halos=info.get("star_halos", []), line_profiles=lines,
                      sky_level=None if level is None else round(level, 6), clipped_fraction=round(clipped, 6),
                      survey_overprediction=info.get("overprediction"))
                return
            except Cancelled:
                raise
            except Exception as e:                                    # noqa: BLE001  offline, outside the survey, no plate solution: the sample-based models follow
                s.add("gradient", "sky survey reference (skyref)", "failed" if method == "reference" else "skipped", time.time() - t0, note=f"{type(e).__name__}: {str(e)[:160]}")
                method = "auto"
        if method in ("auto", "graxpert"):
            try:
                src, dst = self._file(self.arr, "bge_in.fits"), self._out("bge_out.fits")
                meta = tools.graxpert.background_extraction(src, dst, smoothing=smoothing, correction=p["bg_correction"],
                                                            gpu=self.gpu, progress=s.sub, checkpoint=s.checkpoint)
                self.arr = _sanitize(fitsio.read_rgb(dst)[0])
                s.add("gradient", "graxpert", seconds=time.time() - t0, smoothing=smoothing,
                      correction=meta["correction"], model=meta.get("model"), providers=meta.get("providers"))
                return
            except Cancelled:
                raise
            except (ToolUnavailable, ToolError) as e:
                s.add("gradient", "graxpert", "failed", time.time() - t0, note=str(e))
                if method == "graxpert":                                 # chosen explicitly: recorded, nothing else runs in its place
                    return
        # Siril: polynomial or RBF subtraction (also the fallback when the AI model is missing)
        if method == "poly":
            cmd = f"subsky {int(np.clip(p['bg_degree'], 1, 4))} -samples=20 -tolerance=1.0"
        else:
            cmd = f"subsky -rbf -samples=20 -tolerance=1.0 -smooth={smoothing:.2f}"
        t0 = time.time()
        try:
            out, _ = _siril_image(self.work, s, "bg", self.arr, self.header, cmd, "Removing gradient")
            self.arr = _sanitize(out)
            s.add("gradient", "siril subsky", seconds=time.time() - t0, command=cmd)
        except SIRIL_FAILS as e:
            s.add("gradient", "siril subsky", "failed", time.time() - t0, note=str(e).splitlines()[0])

    def _survey_gradient(self):
        """The NSNS maps on the stack's grid (cached in ``skyref.npz``), scaled to the image; the gradient is the large-scale rest (skyref.fit); returns (model (H, W, 3), info, maps)."""
        from astropy.wcs import WCS
        # the celestial axes only: the RGB file's header has NAXIS = 3, and astropy refuses SIP distortions with a
        # third axis ("SIP distortions only work in 2 dimensions") - the survey gradient was then skipped on every
        # plate-solved image (IC 1805, 2026-10-16)
        wcs = WCS(self.header, naxis=2)
        shape = self.arr.shape[1:]
        key = json.dumps([wcs.to_header_string()[:4000], list(shape), skyref_mod.SURVEYS, skyref_mod.FACTOR, skyref_mod.FETCH_VERSION])
        path = _p(self.session, "skyref.npz")
        refs, source = None, ""
        if os.path.exists(path):
            try:
                z = np.load(path)
                if str(z["key"]) == key:
                    refs = z["refs"].astype(np.float32)
                    source = str(z["source"]) if "source" in z else ""
            except Exception:                                         # noqa: BLE001
                refs = None
        if refs is None:
            refs, source = skyref_mod.fetch(wcs, shape)
            np.savez_compressed(path, key=key, refs=refs, source=source)
        # the survey's own scattered light around bright stars is not emission (skyref.remove_star_halos)
        refs, halos = skyref_mod.remove_star_halos(refs, skyref_mod.bright_stars(wcs, shape))
        img = np.ascontiguousarray(np.moveaxis(self.arr, 0, -1), np.float32)
        bg, info = skyref_mod.fit(img, refs, float(skyref_mod.FACTOR), smooth=1.5, source=source)
        info["star_halos"] = [{**h, "map": skyref_mod.SURVEYS[h["map"]][0]} for h in halos]
        return bg.astype(np.float32), info, refs

    def plate_solve(self) -> bool:
        """WCS for SPCC.  The stack job normally solved it already; solve again only when it is missing."""
        s = self.steps
        s.begin("Plate solving")
        if _has_wcs(self.header):
            s.add("platesolve", "none", "skipped", note="the stack is already plate-solved")
            return True
        hints = ""
        if self.header.get("FOCALLEN") and self.header.get("XPIXSZ"):
            scale = float(self.meta.get("scale") or 1.0) or 1.0
            hints = f" -focal={float(self.header['FOCALLEN']):g} -pixelsize={float(self.header['XPIXSZ']) / scale:g}"
        # Why a solve fails on a good frame (IC 1805 / NGC 1499, 2026-10-15): Siril's catalogue is fetched online (NOMAD, and Gaia DR3, from CDS VizieR's TAP
        # service) and the service answers "503 No server is available" now and then; the log said "Server unreachable ... unable to retrieve the remote
        # catalogue", the same frame solved a few minutes later (3 degree field, 1800 stars, 4 s).  So: try NOMAD, then Gaia DR3 (another VizieR table, another
        # query), then both again after a pause; a solve is only reported failed when all of those did.
        attempts = [("nomad", 0.0), ("gaia", 0.0), ("nomad", PLATESOLVE_PAUSE), ("gaia", PLATESOLVE_PAUSE)]
        if tools.gaia_astro.ensure(s.sub, s.checkpoint):                  # the local Gaia astrometric catalogue first (tools.GaiaAstrometric)
            attempts.insert(0, ("localgaia", 0.0))
        last = ""
        for n, (cat, pause) in enumerate(attempts):
            if pause:
                end = time.time() + pause
                while time.time() < end:
                    s.check()
                    time.sleep(min(1.0, max(0.0, end - time.time())))
            t0 = time.time()
            try:
                body = f"platesolve -force{hints} -catalog={cat}"
                if cat == "localgaia":
                    body = "\n".join(tools.gaia_astro.siril_lines() + [body])
                out, hdr = _siril_image(self.work, s, "solve", self.arr, self.header, body, "Plate solving")
                if not _has_wcs(hdr):
                    raise SirilError("Siril reported success but wrote no WCS")
                self.arr = _sanitize(out)
                for card in hdr.cards:                                   # take over the astrometric solution (WCS + SIP)
                    if re.match(r"(CTYPE|CRVAL|CRPIX|CD\d|PC\d|CDELT|CUNIT|CROTA|LONPOLE|LATPOLE|EQUINOX|RADESYS|[AB]P?_|PLTSOLVD|"
                                r"OBJCTRA|OBJCTDEC|RA$|DEC$)", card.keyword):
                        self.header[card.keyword] = (card.value, card.comment)
                s.add("platesolve", "siril", seconds=time.time() - t0, catalog=cat, attempt=n + 1)
                return True
            except Cancelled:
                raise
            except SIRIL_FAILS as e:
                last = str(e).splitlines()[0]
                s.add("platesolve", "siril", "failed", time.time() - t0, note=last, catalog=cat, attempt=n + 1)
        return False

    def psf_correction(self) -> None:
        """BlurXTerminator "Correct Only" before colour calibration (RC-Astro's manual: it makes SPCC more
        consistent).  Only when BXT is licensed and deconvolution is wanted; otherwise nothing runs here."""
        s, p = self.steps, self.p
        s.begin("PSF correction")
        if self.source == "imagemm.fits":
            # (also with ImageMM for one region: correcting the whole image would reshape ImageMM's restored region)
            s.add("psf-correction", "none", "skipped",
                  note="deconvolution by ImageMM" if self.deconv.count("imagemm") == 2 else "ImageMM restored the {} of the image".format(
                      "objects" if self.deconv[0] == "imagemm" else "stars"))
            return
        if float(p["deconvolution"]) <= 0 or self.deconv == ("none", "none"):
            s.add("psf-correction", "none", "skipped", note="deconvolution off")
            return
        if not {"auto", "bxt"} & set(self.deconv):
            s.add("psf-correction", "none", "skipped", note="deconvolution (objects / stars) = {} / {}: no BlurXTerminator".format(*self.deconv))
            return
        t0 = time.time()
        try:
            tools.rcastro.require("bxt")
            self.arr, meta = self._rc("bxt", self.arr, "bxtc", correct_only=True, **self._bxt_overlap())
            self.psf_corrected = True
            s.add("psf-correction", "rc-astro bxt", seconds=time.time() - t0, correct_only=True, flags=meta.get("flags"))
        except Cancelled:
            raise
        except (ToolUnavailable, ToolError) as e:
            s.add("psf-correction", "rc-astro bxt", "unavailable", time.time() - t0, note=str(e))

    def colour(self, solved: bool) -> None:
        s, p = self.steps, self.p
        s.begin("Colour calibration (SPCC)")
        mode = p["white_balance"]
        if mode == "none":
            s.add("colour", "none", "skipped", note="white_balance=none")
            return
        if mode == "auto":
            t0 = time.time()
            try:
                if not solved:
                    raise SirilError("the image is not plate-solved")
                if not _spcc_database_present():
                    raise SirilError("the SPCC sensor/filter database is not installed")
                args, desc = spcc_arguments(self.header, self.meta, p)
                cache = self._gaia_cache(s)
                if cache:                                            # the field's chunk of the Gaia catalogue is cached: SPCC reads it, no Zenodo range requests
                    args = [a if not a.startswith("-catalog=") else "-catalog=localgaia" for a in args]
                    desc += " (cached Gaia chunk)"
                body = "spcc " + " ".join(f'"{a}"' for a in args)
                if cache:
                    body = f'set "core.catalogue_gaia_photo={tools.gaia.dir()}"\n' + body
                for attempt in range(SPCC_ATTEMPTS):
                    try:
                        out, _, log = _siril_image(self.work, s, "spcc", self.arr, self.header, body,
                                                   "Colour calibration (SPCC)", with_log=True)
                        break
                    except SIRIL_FAILS as e:
                        # the Gaia DR3 xp_sampled catalogue is fetched from Zenodo chunk by chunk; a dropped connection fails (or crashes) the command once,
                        # and the next attempt continues from Siril's cache (spcc-cache)
                        if attempt + 1 >= SPCC_ATTEMPTS:
                            raise
                        s.add("colour", "siril spcc", "retry", time.time() - t0, note=str(e).splitlines()[0], attempt=attempt + 1)
                        time.sleep(SPCC_RETRY_PAUSE)
                self.arr = _sanitize(out)
                self.info["spcc"] = {"args": args, "description": desc, "log": log}
                s.add("colour", "siril spcc", seconds=time.time() - t0, sensor=desc, catalog="gaia")
                return
            except Cancelled:
                raise
            except (*SIRIL_FAILS, ValueError) as e:
                note = str(e).splitlines()[0]
                s.add("colour", "siril spcc", "failed", time.time() - t0, note=note)
                self.info["spcc"] = {"failed": note}
                mode = "fallback"
        t0 = time.time()
        if mode in ("stars", "fallback"):
            # the fallback after a failed SPCC is the "stars" calibration, not neutralisation alone: without the channel gains a dual-band OSC stack keeps its raw
            # Bayer balance (G strongest) and every star turns green (M 42 2026-10-15, SPCC crashed on the catalogue download)
            self.arr, det = finish.star_white_balance(self.arr)
            self.arr, det2 = finish.neutralize_background(self.arr)
            s.add("colour", "stars + background neutralisation", seconds=time.time() - t0,
                  note="SPCC failed: white balance from the stars' mean colour (gains normalised to G)" if mode == "fallback" else "", **det, **det2)
        else:                                                        # "background"
            self.arr, det = finish.neutralize_background(self.arr)
            s.add("colour", "background neutralisation", seconds=time.time() - t0, **det)
        self.arr = _sanitize(self.arr)

    def _gaia_cache(self, s) -> dict | None:
        """Fetch (once) and keep the chunks of the Gaia DR3 SPCC catalogue that cover this field (tools.GaiaCatalog); None when the field cannot be placed or the
        download fails: SPCC then reads Zenodo directly as before."""
        t0 = time.time()
        try:
            ra, dec, radius = field_circle(self.header, self.arr.shape[-2:])
        except (KeyError, ValueError, TypeError) as e:
            s.add("colour", "gaia cache", "skipped", note=f"field centre unknown: {e}")
            return None
        try:
            info = tools.gaia.ensure_field(ra, dec, radius, progress=s.sub, checkpoint=s.checkpoint)
        except Cancelled:
            raise
        except (ToolError, OSError) as e:
            s.add("colour", "gaia cache", "failed", time.time() - t0, note=str(e)[:200])
            return None
        s.add("colour", "gaia cache", seconds=time.time() - t0, pixels=info["pixels"], fetched=info["fetched"], ra=round(ra, 3), dec=round(dec, 3), radius_deg=round(radius, 2))
        return info

    def deconvolve(self) -> None:
        """The deconvolution tools, then the gate on what they did to the stars -- judged against the image as the star
        pass found it, the only array whose photometric units the tools share by construction."""
        self._pre_deconv = self.arr.copy()                                # as the star pass found it
        try:
            self._deconvolve_tools()
        finally:
            self._guard_star_flux("deconvolution")

    def _guard_star_flux(self, stage: str) -> None:
        """``star_flux_guard`` at one of the two points where a reference genuinely shares the image's units.

        ``restore`` judges the frame the session handed the chain, when ImageMM restored it, against ``stack.fits`` on
        the same grid -- no alignment, because ``imagemm_stage.match_to_stack`` fitted ImageMM's output to that window
        per channel and both then carry ``normalise_scale``'s single factor.  It runs here, at adoption, because
        everything downstream (white balance, background neutralisation, the star pass) is entitled to move a star's
        light, and after them the frames' units can no longer be read off the image.
        ``deconvolution`` judges the image against what the star pass found, so the verdict names the tools.

        The verdict is a measurement, not a tool, so it lands in the restore record as ``star_photometry`` (the step's
        records stay the list of tools that ran, which ``save`` writes into the FITS HISTORY and the lab prints)."""
        if self.sp.get("star_photometry_guard") is False:
            self.info["star_photometry"] = {**(self.info.get("star_photometry") or {}),
                                            stage: {"skipped": "star_photometry_guard=false"}}
            return
        if stage == "restore":
            if not self.source.endswith("imagemm.fits"):
                return                                                    # the stack is its own reference
            ref, align = self._stack_window(self._phot_scale), False
        else:
            ran = [r for r in self.steps.records if r.get("step") == "deconvolution" and r.get("status") == "done"
                   and r.get("tool") not in (None, "none")]
            if self._pre_deconv is None or not ran:
                return                                                    # no tool reshaped the image
            ref, align = self._pre_deconv, True
        t0 = time.time()
        try:
            self.arr, info = star_flux_guard(self.arr, ref, align=align)
        except Exception as e:                                             # a gate that cannot measure must not cost the frame
            verdict = {"error": str(e).splitlines()[0][:200]}
        else:
            verdict = {**info, "seconds": round(time.time() - t0, 2)}
        self.info["star_photometry"] = {**(self.info.get("star_photometry") or {}), stage: verdict}

    def _deconvolve_tools(self) -> None:
        """Deconvolution per region: ``deconv_method`` the objects, ``deconv_stars_method`` the stars (``deconv_choice``).  Each: auto =
        BlurXTerminator when licensed, else GraXpert, else (GraXpert not installed, or it left the image untouched) Siril Richardson-Lucy;
        bxt / graxpert / rl = that tool only; imagemm (session.py, before this);
        none.  One tool for both regions runs once on the whole image.  Two tools run objects first, then stars (GraXpert's own order):
        BlurXTerminator and GraXpert deconvolve one region by their own controls (BXT Sharpen Nonstellar / Sharpen Stars, the other at 0;
        GraXpert's objects / stars model); Siril RL, which has none, is blended in through the stars' footprint mask (``star_mask``).  A
        tool chosen explicitly that cannot run is recorded and its region left as it is - nothing else runs in its place (the user
        chooses what runs)."""
        s, p = self.steps, self.p
        s.begin("Deconvolution")
        d = float(np.clip(p["deconvolution"], 0, 1))
        obj, stars = self.deconv
        if d <= 0 or (obj, stars) == ("none", "none"):
            s.add("deconvolution", "none", "skipped", note="deconvolution=0" if d <= 0 else "deconvolution (objects / stars) = none")
            return
        if self.source == "imagemm.fits":
            done = [rg for rg, t in (("objects", obj), ("stars", stars)) if t == "imagemm"]
            if len(done) == 2:
                # The image IS deconvolved: ImageMM restored it in the session's restore, on the registered subs, before
                # this step ever saw a stack.  Recording that as "skipped" told the reader nothing had sharpened the data
                # when the session's own metadata says the restoration ran 147 of 150 iterations to convergence on 87 of
                # 108 frames - which is how a correct run comes to be reported as a missing step.  Say what ran, with the
                # run's own numbers, taken from the metadata it wrote.
                mm = _load_json(_p(self.session, "imagemm_meta.json"))
                it, psf = mm.get("iterations") or {}, mm.get("psf") or {}
                s.add("deconvolution", "imagemm", seconds=float(mm.get("seconds_restore") or 0.0),
                      note="done upstream: ImageMM restored the whole image on the registered subs during the session's "
                           "restore, so this step had nothing left to undo",
                      frames_used=mm.get("frames_used"), frames_total=mm.get("frames_total"),
                      iterations=it.get("done"), iterations_max=it.get("max"), converged=it.get("converged"),
                      psf_kernel_fwhm_px=psf.get("kernel_fwhm_px_median"))
                return
        if obj == stars:
            self._deconvolve_region(obj, "both", d)
            return
        for region, tool in (("objects", obj), ("stars", stars)):
            if tool == "none":
                s.add("deconvolution", "none", "skipped", region=region, note=f"deconvolution ({region}) = none")
            elif tool == "imagemm" and self.source == "imagemm.fits":
                continue                                             # recorded by _imagemm_region
            else:
                self._deconvolve_region(tool, region, d)

    def _bxt_overlap(self) -> dict:
        """BlurXTerminator's --overlap when the setting differs from its default (an at-default value is not passed)."""
        try:
            ov = round(float(np.clip(float(self.p.get("bxt_overlap", 0.2)), 0.0, 0.5)), 3)
        except (TypeError, ValueError):
            return {}
        return {} if abs(ov - 0.2) < 1e-9 else {"overlap": ov}

    def _imagemm_confines(self, region: str) -> bool:
        """True when ImageMM restored the other region of this image (``_imagemm_region``): then ``region``'s tool may change only the
        region it was chosen for, through the join's star mask, not ImageMM's restoration of the other one."""
        return (region in ("objects", "stars") and self.source == "imagemm.fits" and self.deconv.count("imagemm") == 1
                and self._mask is not None and self._mask.shape == self.arr.shape[-2:])

    def _deconvolve_region(self, tool: str, region: str, d: float) -> None:
        """``tool`` on ``region`` ("both", "objects" or "stars") at strength ``d``.

        With ImageMM's restoration of the other region (``_imagemm_confines``) the tool's result is kept for its own region only.
        BlurXTerminator and GraXpert run on the whole image whatever their region controls say - BXT's correction pass alone sharpens
        nonstellar structure - and their PSF is the stack's stars': on ImageMM's already-restored objects that was a second
        deconvolution, harder in R and B, whose PSFs the stack carries wider (M 81 2026-11-23, BXT ss 0.35 sn 0 for the stars: the disc's
        1-2 px structure G +83 %, R/G +15 %, B/G +11 %, scales beyond 8 px unchanged - purple-speckled arms and dust lanes after the
        stretch).  So the tool's image is joined with the image it was given exactly as ImageMM's was with the stack (``join_stars``,
        ``of_itself``: the same stars and footprints; each footprint whole, beyond it the change's azimuthal profile out to where the two
        agree): the disc's structure unchanged (1-2 px R/G 1.307 against 1.306), the stars' photometry as on the whole image (median
        1.021).  Blending through the star mask instead cut a bright star's halo change at a neighbour's mask edge - a half-ring.
        Without the join's stars (``_imagemm_region``'s plain-mask path) the tool's result is blended through that mask."""
        confine = self._imagemm_confines(region)
        before = self.arr
        n0 = len(self.steps.records)
        self._run_region_tool(tool, region, d)
        if not confine or self.arr is before:
            return
        out = self.arr
        if self._join is not None and self._join[0].shape == out.shape[-2:]:
            m, stars_, disc_, smooth_ = self._join
            base, other = (before, out) if region == "stars" else (out, before)
            self.arr, _w, jinfo = join_stars(base, other, m, stars_, disc_, smooth_, of_itself=True)
            how = {"through": "join (the stars' footprints and wing profiles)" if region == "stars" else
                   "join (all but ImageMM's stars, their footprints and wing profiles)",
                   "join_extension_median": jinfo.get("extension_median")}
        else:
            w = (self._mask if region == "stars" else 1.0 - self._mask)[None].astype(np.float32)
            self.arr = (before + w * (out - before)).astype(np.float32)
            how = {"through": "join star mask" if region == "stars" else "inverted join star mask"}
        for rec in self.steps.records[n0:]:
            if rec.get("status") == "done":
                rec["params"].update(how, confined=f"ImageMM restored the {'objects' if region == 'stars' else 'stars'}")

    def _run_region_tool(self, tool: str, region: str, d: float) -> None:
        """``tool`` on ``region`` at strength ``d`` (``_deconvolve_region`` confines the result when ImageMM restored the other region)."""
        s = self.steps
        if tool == "imagemm":
            s.add("deconvolution", "imagemm", "unavailable", region=region,
                  note="ImageMM runs in the session's restore on the registered subs (Session.run_denoise), not on a stack")
            return
        if tool == "graxpert":
            self._graxpert_deconvolve(d, region)
            return
        if tool in ("auto", "bxt"):
            t0 = time.time()
            if str(self.p.get("bxt_mode") or "sharpen") == "correct_only":
                # the user's BlurXTerminator mode: the correct-only pass (psf_correction) is the whole of it - no sharpening
                if self.psf_corrected:
                    s.add("deconvolution", "rc-astro bxt", "skipped", region=region, mode="correct_only",
                          note="BlurXTerminator mode = correct only: the PSF corrected (step psf-correction), nothing sharpened")
                    return
                try:
                    tools.rcastro.require("bxt")
                    bxt_ok = True
                except (ToolUnavailable, ToolError):
                    bxt_ok = False
                if bxt_ok or tool == "bxt":
                    # (BXT can run but its correct-only pass did not - ImageMM restored part of the image - or BXT alone was chosen and
                    # cannot run: either way BXT does not sharpen; only Auto with BXT missing goes on down its chain)
                    s.add("deconvolution", "rc-astro bxt", "skipped" if bxt_ok else "unavailable", region=region, mode="correct_only",
                          note="BlurXTerminator mode = correct only: nothing sharpened (its correct-only pass: see psf-correction)")
                    return
            try:                                                     # BlurXTerminator sharpening (auto PSF)
                tools.rcastro.require("bxt")
                # BXT sharpen with the 1-2 h smart-scope values (research/pro-workflow.md A5/B3: Sharpen Stars 0.25-0.35, Nonstellar 0.5-0.6, halos 0; Brecher's 0.5/0.9 are
                # for 15-19 h stacks, AstroPipe's 0.25/0.60/0 for smart-scope data); the lower end on the noisiest data (finish.bxt_ss / bxt_sn).  One region only:
                # the other's sharpening at 0 (RC-Astro: Sharpen Stars / Sharpen Nonstellar act on the stars / the nonstellar structure).
                snr = self.snr()
                ss, sn = round(finish.bxt_ss(snr), 3), round(finish.bxt_sn(snr), 3)     # research/pro-workflow.md A5: 1-2 h stacks ss 0.25-0.35, sn 0.5-0.6
                ash = 0.0
                if not _flag(self.p.get("bxt_auto", True)):                # the user's (or a study's) own BXT values
                    ss = round(float(np.clip(self.p.get("bxt_sharpen_stars", ss), 0.0, 0.7)), 3)
                    sn = round(float(np.clip(self.p.get("bxt_sharpen_nonstellar", sn), 0.0, 1.0)), 3)
                    ash = round(float(np.clip(self.p.get("bxt_halos", 0.0), -0.5, 0.5)), 3)
                if region == "objects":
                    ss = 0.0
                elif region == "stars":
                    sn = 0.0
                extra: dict = {}
                fwhm = float(self.meta.get("fwhm_px") or 0)
                psf_d = float(self.p.get("bxt_psf_diameter") or 0.0)
                if psf_d > 0:                                           # the user's PSF diameter (BXT's Automatic PSF off)
                    extra = {"ansp": False, "nsd": round(min(8.0, psf_d), 2)}
                elif self.p.get("bxt_manual_psf") and 1.0 < fwhm:        # RC-Astro manual: PSF diameter = the measured star FWHM in px (max 8)
                    extra = {"ansp": False, "nsd": min(8.0, fwhm)}
                extra.update(self._bxt_overlap())
                self.arr, meta = self._rc("bxt", self.arr, "bxt", ss=ss, sn=sn, ash=ash, **extra)
                s.add("deconvolution", "rc-astro bxt", seconds=time.time() - t0, region=region, ss=round(ss, 3), sn=round(sn, 3), ash=ash, snr=round(snr, 2),
                      strengths="signal-to-noise" if _flag(self.p.get("bxt_auto", True)) else "manual", flags=meta.get("flags"), **extra)
                return
            except Cancelled:
                raise
            except (ToolUnavailable, ToolError) as e:
                s.add("deconvolution", "rc-astro bxt", "unavailable", time.time() - t0, region=region, note=str(e))
            if tool == "bxt":
                return
            if tools.graxpert.available():                           # auto: GraXpert next, Siril RL only when GraXpert cannot run
                if self._graxpert_deconvolve(d, region):
                    return
            else:
                s.add("deconvolution", "graxpert", "unavailable", region=region, note="GraXpert is not installed")
        t0 = time.time()
        # DESIGN: rl -iters=10..30 -alpha=3000 -tv, with -mul: Richardson-Lucy's own multiplicative update.  Without it Siril
        # runs gradient descent with a 0.0005 step (its help: "By default the gradient descent method is used with a default
        # step size of 0.0005") and 10-30 iterations left the image as it was (M 81 2026-11-23: the brightest peak 0.7320 ->
        # 0.7328).  fftw_timelimit=0 = FFTW "estimate" planning: with Siril's default
        # (measure, 60 s per plan) the first run on every new image size spent 10+ minutes planning FFTs (measured:
        # 1200 px crop 101 s -> 6 s once the wisdom existed; with the limit at 0 a 1800 px crop takes 13 s from scratch).
        iters = int(round(10 + 20 * d))
        try:
            w = 1.0
            if region != "both" and not self._imagemm_confines(region):   # Siril's rl has no star / nonstellar control: blended in through the
                # star mask (with ImageMM's other region _deconvolve_region blends it, through the same mask - not twice)
                m = self.star_mask()
                w = (m if region == "stars" else 1.0 - m)[None]
            # the PSF: the image's own stars stacked (makepsf load) - Siril's makepsf stars is a fitted Gaussian / Moffat without the
            # real wing, and RL left the wing's light where it was, a ring detached from every sharpened core (M 81: the lobe 2.5 %
            # of the peak at 7 px).  Too few isolated stars: makepsf stars.
            psf, n_psf = empirical_psf(self.arr[1] if self.arr.shape[0] > 1 else self.arr[0])
            if psf is not None:
                from astropy.io import fits as _fits
                _fits.PrimaryHDU(psf).writeto(os.path.join(self.work, "rl_psf.fit"), overwrite=True)
                mk = "makepsf load rl_psf.fit"
            else:
                mk = "makepsf stars"
            out, _ = _siril_image(self.work, s, "rl", self.arr, self.header,
                                  f"set core.fftw_timelimit=0\n{mk}\nrl -iters={iters} -alpha=3000 -tv -mul\n"
                                  "set core.fftw_timelimit=60", "Deconvolution",
                                  timeout=RL_TIMEOUT)
            out = np.nan_to_num(np.asarray(out, np.float32), nan=0.0, posinf=1.0, neginf=0.0)
            # local deringing: RL's dark rings round the stars (-2.5 % of the peak at 3-5 px with a correct PSF; any regularisation
            # left -1.5 %) held at the local background - 3 sigma (the star-disc-aware bound of the ImageMM restoration,
            # veralux_imagemm.local_background) and never above the input: PixInsight's local deringing support, in effect
            out, n_der = rl_dering(self.arr, out)
            # on the input's scale: RL conserves the flux and lifts star cores above 1 (2.7 on M 81).  _sanitize divided the WHOLE
            # result by its maximum, and the blend then mixed two scales: the galaxy and the sky came out 44 % darker.  Only the
            # pixels above 1 are brought to 1, each pixel's channels by one factor (its colour kept), as ImageMM's restoration is.
            from .imagemm_stage import clip_preserving_colour
            res, n_over = clip_preserving_colour(out)
            self.arr = (self.arr + np.float32(d) * w * (res - self.arr)).astype(np.float32)     # strength = linear blend
            s.add("deconvolution", "siril rl", seconds=time.time() - t0, region=region, iterations=iters, alpha=3000, tv=True, method="multiplicative",
                  psf=f"empirical ({n_psf} stars)" if psf is not None else "makepsf stars", deringed_px=n_der,
                  blend=round(d, 2), cores_above_1=n_over, **({"through": "star mask" if region == "stars" else "inverted star mask"} if region != "both" else {}))
        except SIRIL_FAILS as e:
            s.add("deconvolution", "siril rl", "failed", time.time() - t0, region=region, note=str(e).splitlines()[0])

    def image_fwhm(self) -> float | None:
        """The image's star FWHM in px, measured on the linear image itself (lab.metrics.star_fwhm: twice the half-light radius of isolated, unsaturated stars) -
        GraXpert's "Image FWHM (in pixels)".  The registration's per-sub FWHM in stack_meta is not used: it is measured on the subs by Siril's PSF fit and need not
        match the stack (Sh2-131 two nights: 8.9 px recorded, 4.5 px on the stack).  With ImageMM for one region the image is ImageMM's restoration joined
        with the stack, and the other region - the one GraXpert deconvolves - is the stack's: its FWHM is measured on the stack (``_psf_image``); on the
        joined image the isolated faint stars measured are ImageMM's restored ones (Sh2-131: 2.3 px for the stack's ~7 px stars)."""
        from .lab import metrics as MX
        src = self.arr if self._psf_image is None else self._psf_image
        try:
            v = float(MX.star_fwhm(np.ascontiguousarray(np.moveaxis(src, 0, -1)), float(src.max())))
        except Exception:                                             # noqa: BLE001
            return None
        return v if np.isfinite(v) and v > 0 else None

    def _graxpert_deconvolve(self, d: float, region: str) -> bool:
        """GraXpert AI deconvolution (``graxpert -cmd deconv-obj`` / ``deconv-stellar``, its models since 3.1) on the linear image: ``-strength`` = the Deconvolution
        slider (GraXpert: 0 none .. 1 maximum), ``-psfsize`` = the image FWHM in px (GraXpert / Siril's GraXpert interface: "Image FWHM (in pixels)").  GraXpert works on
        each tile through a log transform and its inverse, so it takes linear data as it is.  False = GraXpert left the image untouched (auto then runs Siril RL)."""
        s = self.steps
        try:
            fwhm = float(self.sp.get("graxpert_psfsize") or 0) or None       # the user's -psfsize; 0 = measured
        except (TypeError, ValueError):
            fwhm = None
        if fwhm is None:
            fwhm = self.image_fwhm()
        if fwhm is None:
            s.add("deconvolution", "graxpert", "failed", region=region,
                  note="the image FWHM could not be measured (too few isolated stars): set GraXpert PSF size in the options")
            return False
        for i, kind in enumerate(GRAXPERT_DECONV[region]):
            t0 = time.time()
            try:
                # the luminance deconvolved, the colour the data's (deconvolve_luminance): GraXpert runs each channel through its own
                # log transform and network, and its channels came out shaped apart - red cores in cyan rings, olive and green
                # rims, a cyan polygon on a saturated double (Sh2-157, M 42 2026-12-11)
                before = self.arr
                lum0 = finish.luminance(before)
                src, dst = self._file(lum0, f"gxdc_{kind}_in.fits"), self._out(f"gxdc_{kind}_out.fits")
                meta = tools.graxpert.deconvolve(src, dst, kind=kind, strength=d, psfsize=fwhm, gpu=self.gpu, progress=s.sub, checkpoint=s.checkpoint)
                self.arr = deconvolve_luminance(before, lum0, fitsio.read_rgb(dst)[0][0])
                extra = {}
                if kind == "obj":
                    # the objects model works in log space too: on and next to clipped pixels it drew polygons round saturated plateaus
                    # and rings into the stars beside them (M 42 2026-12-11: a green-ringed companion 14 px from a saturated star,
                    # which the star pass then took as its reference).  There the input stands (keep_clipped)
                    self.arr, n_kept = keep_clipped(self.arr, before, clipped_mask(before, fwhm), conserve_window(fwhm))
                    extra["clipped_px_kept"] = n_kept
                if kind == "stellar":                                  # its log-space residual does not conserve a star's light (conserve_star_light)
                    self.arr, extra["star_light"] = conserve_star_light(self.arr, before, fwhm)
                s.add("deconvolution", f"graxpert deconvolution ({'objects' if kind == 'obj' else 'stars'})", seconds=time.time() - t0, region=region, strength=round(d, 3),
                      psfsize=round(fwhm, 2), model=meta.get("model"), providers=meta.get("providers"), **extra)
            except Cancelled:
                raise
            except (ToolUnavailable, ToolError) as e:
                s.add("deconvolution", f"graxpert deconvolution ({'objects' if kind == 'obj' else 'stars'})",
                      "unavailable" if isinstance(e, ToolUnavailable) else "failed", time.time() - t0, region=region, note=str(e))
                return i > 0
        return True

    def _guard_denoise(self, run, strength: float, label: str, key: str) -> None:
        """The denoiser must not buy the sky with the stars -- and if it does, the frame pays back what it can.

        A denoiser has no reason to touch a star's light: the stack already averaged that noise out.  Measured against
        the image as it was handed to the step, C 49's linear went from 1.03 to 0.87 of the frames' light through the
        denoise step alone (GraXpert), C 20 EXP_15 from 1.05 to 0.96.  So once the tool has run, the star population is
        measured; when the *median* star has lost more than ``GUARD_TOL`` the same tool is asked again, weaker, on the
        same input -- ``pro.Finisher._close_sky_noise``'s ladder run in the other direction, bounded by the same kind of
        cap -- and the first candidate inside tolerance is what ships.  At strength 0 the tool does nothing, so the
        ladder always ends with the light the frames took; what that gives up is sky smoothness, and every attempt is
        recorded so the frame says which of the two it chose.  No pixel swapping here: a patch of unsmoothed stack in
        the middle of a denoised sky is its own artifact.
        """
        ref, s = self._pre_denoise, self.steps
        if ref is None or self.sp.get("star_photometry_guard") is False or strength <= 0.0:
            return
        t0 = time.time()
        try:
            _o, i = star_flux_guard(self.arr, ref, align=True)
            med = i.get("median")
            if med is None or abs(med - 1.0) <= GUARD_TOL:
                verdict = {"strength": strength, "median": med, "stars": i.get("stars"), "kept": strength}
            else:
                attempts = [{"strength": strength, "median": med}]
                best, best_arr, kept = None, None, strength
                ladder = [round(float(v), 3) for v in np.linspace(strength, 0.0, DENOISE_DESCALATION + 1)][1:]
                for a in ladder:
                    try:
                        cand = ref.copy() if a <= 0.0 else run(ref.copy(), a)
                        _o, ci = star_flux_guard(cand, ref, align=True)
                    except Cancelled:
                        raise
                    except (ToolUnavailable, ToolError) as e:                 # the tool refuses to go weaker: keep what is good
                        attempts.append({"strength": a, "error": str(e).splitlines()[0][:120]})
                        continue
                    cm = ci.get("median")
                    attempts.append({"strength": a, "median": cm})
                    if cm is not None and abs(cm - 1.0) <= GUARD_TOL:
                        best, best_arr, kept = a, cand, a
                        break
                if best is not None:
                    self.arr = best_arr
                    for r in reversed(s.records):                              # the step's record describes the picture that shipped
                        if r.get("tool") == label and key in (r.get("params") or {}):
                            r["params"][key] = best                           # the tool's kwargs live under ``params``
                            break
                verdict = {"strength": strength, "median": med, "stars": i.get("stars"),
                           "kept": kept, "attempts": attempts, "tolerance": GUARD_TOL}
        except Exception as e:                                                 # a gate that cannot measure must not cost the frame
            verdict = {"error": str(e).splitlines()[0][:200]}
        self.info["star_photometry"] = {**(self.info.get("star_photometry") or {}), "denoise": verdict}
        self.info["star_photometry"]["denoise"]["seconds"] = round(time.time() - t0, 2)

    def denoise(self) -> None:
        """``denoise_method`` (the linear image): auto = NoiseXTerminator when licensed, else GraXpert, else Siril; nxt / graxpert / siril = that tool only (recorded
        and left out when it cannot run); none.  Cosmic Clarity Denoise is a finishing setting (``cc_denoise``) on the stretched image."""
        s, p = self.steps, self.p
        s.begin("Noise reduction")
        d = float(np.clip(p["denoise"], 0, 1))
        method = self.sp.get("denoise_method") or "auto"
        if d <= 0 or method == "none":
            s.add("denoise", "none", "skipped", note="denoise=0" if d <= 0 else "denoise_method=none")
            return
        # THE noise reduction of the picture (the render's wavelet pass only removes the grain this leaves): an AI denoiser on the linear data, strength by
        # the measured signal-to-noise (NXT --dn 0.9 .. 0.6, GraXpert 1.0 .. 0.6; finish.nxt_dn / graxpert_strength), scaled by the ``denoise`` setting (1 at its
        # default 0.95).  On IC 1805 (SNR 2) a light pass (NXT 0.28) left a pixel noise 20 x the nebula's signal, which the stretch then turned into blotches;
        # GraXpert 1.0 on the same linear data resolves the Heart's filaments.
        snr = self.snr()
        scale = min(1.0, d / 0.95)
        manual = not _flag(p.get("linear_denoise_auto", True))      # the tool's own strength, not the signal-to-noise ladder x the slider
        mstrength = float(np.clip(p.get("linear_denoise_strength", 0.7), 0.0, 1.0))
        order = {"nxt": ["nxt"], "graxpert": ["graxpert"], "siril": ["siril"]}.get(method, ["nxt", "graxpert", "siril"])
        self._pre_denoise = self.arr.copy()                             # what the step was handed, for the star gate below
        for tool in order:
            t0 = time.time()
            if tool == "nxt":
                try:
                    tools.rcastro.require("nxt")
                    dn = round(mstrength if manual else finish.nxt_dn(snr) * scale, 3)
                    extra = {"it": int(np.clip(int(p.get("nxt_iterations", 2) or 2), 1, 5))} if manual else {}
                    self.arr, meta = self._rc("nxt", self.arr, "nxt", dn=dn, **extra)
                    s.add("denoise", "rc-astro nxt", seconds=time.time() - t0, dn=dn, snr=round(snr, 2), strengths="manual" if manual else "signal-to-noise",
                          flags=meta.get("flags"), **extra)
                    self._guard_denoise(lambda a, st: self._rc("nxt", a, "nxt", dn=st, **extra)[0], dn, "rc-astro nxt", "dn")
                    return
                except Cancelled:
                    raise
                except (ToolUnavailable, ToolError) as e:
                    s.add("denoise", "rc-astro nxt", "unavailable", time.time() - t0, note=str(e))
            elif tool == "graxpert":
                def run(a: np.ndarray, st: float):                      # the same call, on any input at any strength
                    src, dst = self._file(a, "gxd_in.fits"), self._out("gxd_out.fits")
                    meta = tools.graxpert.denoise(src, dst, strength=st, gpu=self.gpu, progress=s.sub, checkpoint=s.checkpoint)
                    return _sanitize(fitsio.read_rgb(dst)[0]), meta
                try:
                    strength = round(mstrength if manual else finish.graxpert_strength(snr) * scale, 3)
                    self.arr, meta = run(self.arr, strength)
                    s.add("denoise", "graxpert", seconds=time.time() - t0, strength=strength, snr=round(snr, 2), model=meta.get("model"),
                          providers=meta.get("providers"))
                    self._guard_denoise(lambda a, st: run(a, st)[0], strength, "graxpert", "strength")
                    return
                except Cancelled:
                    raise
                except (ToolUnavailable, ToolError) as e:
                    s.add("denoise", "graxpert", "unavailable", time.time() - t0, note=str(e))
            else:
                mod = round(mstrength if manual else min(1.0, 0.85 * d), 2)
                def run(a: np.ndarray, m: float):
                    out, _ = _siril_image(self.work, s, "dn", a, self.header, f"denoise -mod={m}", "Noise reduction")
                    return _sanitize(out)
                try:
                    self.arr = run(self.arr, mod)
                    s.add("denoise", "siril denoise", seconds=time.time() - t0, mod=mod)
                    self._guard_denoise(run, mod, "siril denoise", "mod")
                    return
                except SIRIL_FAILS as e:
                    s.add("denoise", "siril denoise", "failed", time.time() - t0, note=str(e).splitlines()[0])

    def save(self) -> dict:
        s = self.steps
        hdr = self.header.copy()
        for r in s.records:
            if r["status"] == "done" and r["tool"] != "none":
                hdr.add_history(f"AstroPhoto Studio {__version__}: {r['step']} with {r['tool']}")
        fitsio.write_rgb(_p(self.session, "linear.fits"), self.arr, hdr)
        lum = finish.luminance(self.arr)
        ran = [r["tool"] for r in s.records if r["status"] == "done" and r["tool"] != "none"]
        return {"created": datetime.now().isoformat(timespec="seconds"), "steps": s.records, "tools": ran,
                "scale": self.scale, "wcs": _has_wcs(self.header), "dual_band": self.dual, "spcc": self.info["spcc"], "snr": self.info.get("snr"),
                "star_photometry": self.info.get("star_photometry"),
                "deconv_method": self.deconv[0], "deconv_stars_method": self.deconv[1], "denoise_method": str(self.sp.get("denoise_method") or "auto"),
                "stats": {"median": round(float(np.median(finish.sample(lum))), 6),
                          "noise_sigma": round(finish.lower_half_sigma(finish.sample(lum)), 6),
                          "max": round(float(self.arr.max()), 4)},
                "name": " + ".join(ran) or "none",
                "params": {k: self.p[k] for k in ("background", "bg_method", "bg_correction", "bg_smoothing",
                                                  "white_balance", "denoise", "deconvolution")}}


def restore(session_dir: str, stack_meta: dict, stack_params: dict, params: dict, progress=None, checkpoint=None) -> dict:
    """Linear restoration: [satellite trails] -> gradient -> plate solve -> [BXT correct only] -> colour calibration -> deconvolution
    -> light denoise, ``stack.fits`` -> ``linear.fits`` (+ ``restore_meta.json``).

    Each step tries its best tool and falls back (GraXpert -> Siril RBF; SPCC -> background neutralisation +
    rmgreen; auto: BXT -> Siril Richardson-Lucy; NXT -> GraXpert -> Siril denoise) and records what ran; a deconvolution / denoise tool chosen explicitly
    (``deconv_method`` / ``deconv_stars_method`` bxt / rl / graxpert for the objects / the stars, ``denoise_method`` nxt / graxpert / siril) runs alone.  Cosmic Clarity (SetiAstro, through siril-scripts'
    CosmicClarity_Native.py) is the optional path: here ``satellite_removal`` (on the stack) and, in remove_stars, DarkStar; its Sharpen / Denoise (``cc_sharpen``,
    ``cc_denoise``) and Super-Resolution (``superres_method``) run on the stretched image (pro.Finisher / export), where they keep the flux - on this pipeline's
    linear data they did not (6.2 x / 2.2 x / 0.75 x the flux, Sh2-131 2026-10-24).  RC-Astro's
    BlurXTerminator manual puts "Correct Only" before colour calibration (it makes SPCC more consistent), so
    that half of BXT runs before SPCC and the sharpening half after it."""
    p = {**DEFAULTS, **(params or {})}
    r = Restorer(session_dir, stack_meta or {}, stack_params or {}, p, progress, checkpoint)
    t0 = time.time()
    r.satellite()
    r.background()
    solved = r.plate_solve()
    r.psf_correction()
    r.colour(solved)
    r.deconvolve()
    r.denoise()
    r.steps.begin("Saving linear image")
    meta = r.save()
    meta["seconds"] = round(time.time() - t0, 1)
    _save_json(_p(session_dir, "restore_meta.json"), meta)
    return meta


# =========================================================================== star removal

STAR_FILES = ("starless.fits", "stars.fits")


def _linear_source(session: str) -> str:
    for name in ("linear.fits", "stack.fits"):
        if os.path.exists(_p(session, name)):
            return _p(session, name)
    raise RuntimeError("Nothing to process: stack the dataset first")


def _imagemm_sigma(session: str) -> float | None:
    """The latent resolution (Gaussian sigma, px) of a 1.x ImageMM restoration the linear image comes from, or None.
    VeraLux ImageMM's stars are partially deconvolved PSFs, not Gaussians of a latent sigma: restricting its star layer to
    such footprints (``_compact_star_layer``) gave the bright stars a cyan glow and a dark ring (IC 1805, 2026-10-21),
    so it has no Eq. 11 sigma and the step stays off for it."""
    rm = _read_json_quiet(_p(session, "restore_meta.json"))
    if not rm or rm.get("deconvolution_by") != "imagemm":
        return None
    try:
        sig = float(((rm.get("imagemm_info") or {}).get("psf") or {}).get("eq11", {}).get("sigma") or 0)
    except (TypeError, ValueError, AttributeError):
        return None
    return sig if sig > 0 else None


def _restored_by_imagemm(session: str) -> bool:
    rm = _read_json_quiet(_p(session, "restore_meta.json"))
    return bool(rm) and rm.get("deconvolution_by") == "imagemm"


def _fill_starless_under_stars(lin: np.ndarray, starless: np.ndarray, stars: np.ndarray, nsig: float = 20.0,
                               r_max: int = 24, sky_in: int = 25, sky_out: int = 35):
    """The star remover's starless layer raised back to the sky where it was dug out round a star; the star layer gives
    that light up (starless + stars stays the linear image, nothing is added).

    StarXTerminator is trained on stars with halos: round the compact stars of an ImageMM restoration it still removes a
    halo-sized disc (M 31 2026-10-22: out to 10-12 px round the bright stars, while the restored star itself ends at
    4 px and the linear image is at the sky there within 1 sigma) - after the finish's denoise and stretch a dark disc
    round every bright star.  For each star of the star layer peaking above ``nsig`` x the starless noise (brightest
    first): the sky is the median of the starless layer in the ``sky_in``-``sky_out`` px annulus; the deficit radius is
    where the starless layer's ring medians are back within one standard error of that sky (at most ``r_max``); inside
    it every ring is offset up to the sky (an offset: the texture stays), never above the linear image."""
    noise = finish.lower_half_sigma(finish.sample(finish.luminance(starless)))
    lum = np.ascontiguousarray(stars.max(0), np.float32)
    pk = (lum == cv2.dilate(lum, np.ones((9, 9), np.uint8))) & (lum > nsig * max(noise, 1e-12))
    ys, xs = np.nonzero(pk)
    order = np.argsort(-lum[ys, xs])
    C, H, W = starless.shape
    R = sky_out
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
    rb = np.rint(np.hypot(yy, xx)).astype(int)
    ann = (rb >= sky_in) & (rb <= sky_out)
    out = starless.copy()
    filled, radii, raised = 0, [], 0.0
    for j in order:
        y, x = int(ys[j]), int(xs[j])
        if not (R <= y < H - R and R <= x < W - R):
            continue
        hit = False
        for c in range(C):
            win = out[c, y - R:y + R + 1, x - R:x + R + 1]
            lw = lin[c, y - R:y + R + 1, x - R:x + R + 1]
            sky = float(np.median(win[ann]))
            sd = 1.4826 * float(np.median(np.abs(win[ann] - sky)))
            prof = np.array([float(np.median(win[rb == k])) for k in range(r_max + 3)])
            se = np.array([1.2533 * sd / np.sqrt(max(1, int((rb == k).sum()))) for k in range(r_max + 3)])
            back = [k for k in range(1, r_max + 1) if (prof[k:k + 3] >= sky - se[k:k + 3]).all()]
            rd = back[0] if back else r_max
            if rd <= 1:
                continue
            new = win.copy()
            for k in range(rd):
                d = sky - prof[k]
                if d > 0:
                    m = rb == k
                    new[m] = np.minimum(win[m] + d, lw[m])
            raised += float((new - win).sum())
            out[c, y - R:y + R + 1, x - R:x + R + 1] = new
            hit = True
            if c == (1 if C > 1 else 0):
                radii.append(rd)
        filled += int(hit)
    stars_out = np.maximum(lin - out, 0.0).astype(np.float32)
    return out.astype(np.float32), stars_out, {"stars": int(len(order)), "filled": filled,
                                               "radius_px_median": float(np.median(radii)) if radii else None,
                                               "raised_flux_fraction": round(raised / max(float(stars.sum()), 1e-12), 4)}


def _read_json_quiet(path: str):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:                                                 # noqa: BLE001
        return None


def _compact_star_layer(lin: np.ndarray, stars: np.ndarray, sigma: float, k_sigma: float = 4.0, nsig: float = 3.0):
    """The star layer of an ImageMM restoration restricted to its stars' footprints.  A restored star is the
    latent's Gaussian of ``sigma`` px (Eq. 11: the PSF is in the kernels, not in the image), so its light lies within
    ``k_sigma`` sigma of its peak; what the star remover put in the star layer beyond that is sky - StarXTerminator,
    trained on stars with halos, takes a disc of sky out round the compact restored stars (IC 1805: -1.2 % of the
    sky to 20 px), and the star layer's own processing then turned it into a dark disc round every bright star.
    That light goes back to the starless layer; starless + stars stays the linear image.  A footprint is kept
    round every star-layer peak above ``nsig`` x the sky noise (3: the faint stars the restoration resolved
    stay stars; at 5 they would go back to the starless layer, whose noise reduction removes them).  Peaks are
    local maxima over the star's own width (2 sigma), so a fainter star within the footprint radius of a
    brighter one keeps its own footprint.

    Inside a footprint the remover's starless may still sit below the sky round it (the same trained-halo
    depression, now under the star): the star layer then carries that deficit, and the star reduction of the
    recombination (pro.recombine, DSA) shrinks it with the star - a dark disc of the footprint's size.  There the
    starless layer is offset up until its median matches the local sky, the median of the starless layer in
    the ring 1-4 px outside the footprints (the sky annulus of aperture photometry), never above the image.  Returns (starless, stars, info)."""
    from scipy.ndimage import maximum_filter
    R = max(2, int(math.ceil(k_sigma * float(sigma))))
    lum = np.ascontiguousarray(stars.max(0), np.float32)
    noise = finish.lower_half_sigma(finish.sample(finish.luminance(np.maximum(lin - stars, 0))))
    w_pk = 2 * max(1, int(math.ceil(2 * float(sigma)))) + 1
    thr = nsig * max(noise, 1e-12)
    peaks = (lum == maximum_filter(lum, size=w_pk)) & (lum > thr)
    # each star's footprint to where its Gaussian falls to the detection level, sigma sqrt(2 ln(peak / thr)), and
    # at least k_sigma sigma: a fixed 4 sigma left the outskirts of the brightest restored stars (peaks 1e4 x the
    # noise: 3 sigma at 4 sigma radius) in the starless layer as faint dots
    foot_u8 = np.zeros(lum.shape, np.uint8)
    py_, px_ = np.nonzero(peaks)
    rad = np.maximum(R, np.ceil(float(sigma) * np.sqrt(2.0 * np.log(np.maximum(lum[py_, px_] / thr, 1.0))))).astype(int)
    for yq, xq, rq in zip(py_.tolist(), px_.tolist(), rad.tolist()):
        cv2.circle(foot_u8, (xq, yq), int(rq), 1, -1)
    foot = foot_u8 > 0
    stars_c = np.where(foot[None], stars, 0.0).astype(np.float32)
    moved = float((stars - stars_c).sum())
    starless = (lin - stars_c).astype(np.float32)
    # the local sky under each footprint: the median of the starless pixels in the 4 px ring round it that lie
    # outside every footprint (a median: a neighbour's light or the restored star's own residual wing in the ring
    # must not lift the sky - with a sky above the star's edge the star would lose its footprint's light)
    from scipy.ndimage import find_objects, label
    lab, nlab = label(foot)
    ring_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    H, W = foot.shape
    raised = 0.0
    for q, sl in enumerate(find_objects(lab), start=1):
        if sl is None:
            continue
        y0, y1 = max(0, sl[0].start - 5), min(H, sl[0].stop + 5)
        x0, x1 = max(0, sl[1].start - 5), min(W, sl[1].stop + 5)
        comp = lab[y0:y1, x0:x1] == q
        ring = (cv2.dilate(comp.astype(np.uint8), ring_k) > 0) & ~foot[y0:y1, x0:x1]
        if ring.sum() < 8:
            continue
        for c in range(starless.shape[0]):
            win = starless[c, y0:y1, x0:x1]
            # an offset (the footprint's median up to the ring's), not a clip at the sky: the starless texture stays
            d = float(np.median(win[ring])) - float(np.median(win[comp]))
            if not d > 0:
                continue
            new = np.where(comp, np.minimum(win + d, lin[c, y0:y1, x0:x1]), win)
            raised += float((new - win).sum())
            starless[c, y0:y1, x0:x1] = new
    stars_c = np.where(foot[None], np.maximum(lin - starless, 0.0), 0.0).astype(np.float32)
    return starless, stars_c, {"radius_px": R, "radius_px_max": int(rad.max()) if len(rad) else R, "stars": int(peaks.sum()),
                               "moved_flux_fraction": round(moved / max(float(stars.sum()), 1e-12), 4),
                               "sky_raised_flux_fraction": round(raised / max(float(stars.sum()), 1e-12), 4)}


def remove_stars(session_dir: str, stack_meta: dict, params: dict, stack_params: dict, progress=None, checkpoint=None) -> dict:
    """Separate the stars: ``linear.fits`` -> ``starless.fits`` + ``stars.fits`` (+ ``starnet_meta.json``).

    Order: StarXTerminator (licensed; RC-Astro: best on linear data) -> StarNet2 ``--linear`` -> none; ``star_removal`` darkstar puts Cosmic Clarity DarkStar
    alone.  The
    star layer is ``linear - starless`` clipped at 0, exact for linear data (RC-Astro: unscreen is for stretched
    images only).  When StarNet2 cannot run on linear data the meta says ``stage: stretched`` and the export
    removes the stars after the stretch instead."""
    p = {**DEFAULTS, **(params or {})}
    sp = stack_params or {}
    steps = _Steps(3, progress, checkpoint)
    t_all = time.time()
    for f in STAR_FILES:
        if os.path.exists(_p(session_dir, f)):
            os.remove(_p(session_dir, f))
    meta: dict = {"tool": "none", "stage": "none", "attempts": [], "created": datetime.now().isoformat(timespec="seconds")}
    wanted = str(p["star_removal"]).lower()
    if not p["star_separation"] or wanted in ("none", "classic"):
        meta["reason"] = "star_separation=false" if not p["star_separation"] else f"star_removal={wanted}"
        _save_json(_p(session_dir, "starnet_meta.json"), meta)
        return meta
    order = {"sxt": ["sxt"], "starnet": ["starnet"], "darkstar": ["darkstar"]}.get(wanted, ["sxt", "starnet"])
    work = _p(session_dir, "process", "stars")
    os.makedirs(work, exist_ok=True)
    src = _linear_source(session_dir)
    lin, header = fitsio.read_rgb(src)
    starless_path = _p(session_dir, "starless.fits")
    ok = False
    for tool in order:
        steps.begin("Star removal")
        t0 = time.time()
        try:
            if tool == "sxt":
                tools.rcastro.require("sxt")
                m = tools.rcastro.run("sxt", src, starless_path, device=_device_gpu(sp), progress=steps.sub,
                                      checkpoint=steps.checkpoint, stars=True)
                side = m.get("stars_path")
                if side and os.path.exists(side):
                    os.remove(side)                                   # recomputed below, the same way for every tool
                meta.update(tool="sxt", stage="linear", flags=m.get("flags"))
            elif tool == "darkstar":
                # Cosmic Clarity DarkStar (siril-scripts CosmicClarity_Native.py) on the linear image: the script stretches it itself and undoes the stretch; additive
                # mode, the star layer is linear - starless below as for every remover (unscreen is for stretched images)
                sl, m = tools.cosmic_clarity.run("darkstar", lin, ["--darkstar-mode", "additive"], work=work, device=_device_gpu(sp), progress=steps.sub,
                                                 checkpoint=steps.checkpoint)
                fitsio.write_rgb(starless_path, np.clip(sl, 0, 1).astype(np.float32), header)
                meta.update(tool="darkstar", stage="linear", command=m["command"], backend=m.get("backend"), device=m.get("device"))
            else:
                try:
                    m = tools.starnet.run(src, starless_path, linear=True, stride=int(p.get("starnet_stride", 256) or 256), progress=steps.sub, checkpoint=steps.checkpoint)
                    meta.update(tool="starnet2", stage="linear", version=m.get("version"), gpu=m.get("gpu"))
                except ToolError as e:
                    meta["attempts"].append({"tool": "starnet2 --linear", "status": "failed", "note": str(e)})
                    if "linear" not in (e.log or str(e)).lower():     # a real failure, not an old CLI without --linear
                        raise
                    # a StarNet2 without --linear (< 2.5): remove the stars after the stretch, in the export
                    meta.update(tool="starnet2", stage="stretched")
                    _save_json(_p(session_dir, "starnet_meta.json"), meta)
                    meta["seconds"] = round(time.time() - t_all, 1)
                    return meta
            ok = True
            meta["attempts"].append({"tool": meta["tool"], "status": "done", "seconds": round(time.time() - t0, 1)})
            break
        except Cancelled:
            raise
        except (ToolUnavailable, ToolError) as e:
            meta["attempts"].append({"tool": tool, "status": "unavailable" if isinstance(e, ToolUnavailable) else "failed",
                                     "note": str(e)})
    if ok:
        steps.begin("Star removal")
        starless, _ = fitsio.read_rgb(starless_path)
        starless = np.clip(np.nan_to_num(starless), 0, 1).astype(np.float32)
        stars = np.maximum(lin - starless, 0).astype(np.float32)
        # the two layers must add up to the linear image exactly (linear data: starless + stars = linear): where the
        # remover's starless came out above the image (its inpainting under a removed star), that light was in
        # neither layer's account and the recombination added it twice
        starless = np.minimum(starless, lin).astype(np.float32)
        if meta["tool"] == "starnet2":              # StarNet leaves the scattered-light wings of bright stars in the starless layer
            t_w = time.time()
            starless, winfo, stars = finish.subtract_star_wings(lin, starless, stars)
            meta["wing_subtraction"] = {**winfo, "seconds": round(time.time() - t_w, 1)}
        sig_mm = _imagemm_sigma(session_dir)
        if sig_mm:
            starless, stars, cinfo = _compact_star_layer(lin, stars, sig_mm)
            meta["imagemm_star_footprint"] = cinfo
        elif _restored_by_imagemm(session_dir):
            starless, stars, finfo = _fill_starless_under_stars(lin, starless, stars)
            meta["imagemm_starless_fill"] = finfo
        fitsio.write_rgb(starless_path, starless, header)
        fitsio.write_rgb(_p(session_dir, "stars.fits"), stars, header)
        sky_noise = finish.lower_half_sigma(finish.sample(finish.luminance(starless)))
        n, per_mp = finish.count_stars(stars, sky_noise)
        meta["stars"] = {"count": n, "per_megapixel": round(per_mp, 1), "min_sigma": 5.0, "sky_noise": round(sky_noise, 6),
                         "flux_fraction": round(float(stars.sum() / max(float(lin.sum()), 1e-9)), 4)}
    meta["seconds"] = round(time.time() - t_all, 1)
    _save_json(_p(session_dir, "starnet_meta.json"), meta)
    return meta


# =========================================================================== export / preview

class _Layers:
    """The images the render needs, loaded once (and reduced for a preview)."""

    def __init__(self, session: str, p: dict, max_side: int | None = None):
        self.session = session
        self.src = _linear_source(session)
        self.base, self.header = fitsio.read_rgb(self.src)
        if os.path.basename(self.src) == "stack.fits":
            self.base, _ = normalise_scale(self.base)
        self.starnet = _load_json(_p(session, "starnet_meta.json"))
        self.stars = None
        self.separate = False
        self.stage = "linear"
        sl, st = _p(session, "starless.fits"), _p(session, "stars.fits")
        if p["star_separation"] and self.starnet.get("tool") not in (None, "none"):
            if self.starnet.get("stage") == "stretched":
                self.stage = "stretched"
            elif os.path.exists(sl) and os.path.exists(st) and os.path.getmtime(sl) >= os.path.getmtime(self.src):
                self.base = fitsio.read_rgb(sl)[0]
                self.stars = fitsio.read_rgb(st)[0]
                self.separate = True
        # the framing is the stack's own: cropped to the user's crop_threshold (minimum frame coverage) in the stack job, nothing trimmed here
        self.fwhm_px = float(_load_json(_p(session, "stack_meta.json")).get("fwhm_px") or 3.0)
        # the linear data went through a denoiser in the restore stage (NXT, GraXpert or Siril): the render's wavelet pass then only cleans the grain
        rm = _load_json(_p(session, "restore_meta.json"))
        self.denoised = os.path.basename(self.src) == "linear.fits" and any(
            r.get("step") == "denoise" and r.get("status") == "done" and r.get("tool") != "none" for r in rm.get("steps", []))
        self.ha_leak = haleak.of_restore(rm) if os.path.basename(self.src) == "linear.fits" else {"why": "the stack was not colour-calibrated"}
        self.sii = sii_mod.Source(session)                                # measured only when a palette asks for it
        if max_side:
            self.fwhm_px *= min(1.0, max_side / max(self.base.shape[1:]))
            self.base = _reduce(self.base, max_side)
            if self.stars is not None:
                self.stars = _reduce(self.stars, max_side)
        self.coverage = _coverage(session, self.base.shape, 0)            # frames per pixel


def _reduce(arr: np.ndarray, max_side: int) -> np.ndarray:
    h, w = arr.shape[1:]
    if max(h, w) <= max_side:
        return arr
    s = max_side / max(h, w)
    size = (max(1, int(round(w * s))), max(1, int(round(h * s))))
    return np.stack([cv2.resize(arr[c], size, interpolation=cv2.INTER_AREA) for c in range(3)])


def _coverage(session: str, shape: tuple, edge: int) -> np.ndarray | None:
    """``coverage.fits``: how many registered frames each pixel of the stack is built from, aligned to the layers the render actually uses (for a preview,
    the same reduction).  None when the stack wrote no map."""
    path = _p(session, "coverage.fits")
    if not os.path.exists(path):
        return None
    try:
        c = np.asarray(fitsio.read_rgb(path)[0], np.float64)
    except Exception:                                                       # noqa: BLE001  a render must never fail over a diagnostic map
        return None
    if c.ndim == 3:
        c = c[0]
    h, w = shape[1:]
    if c.shape != (h, w):
        if c.shape[0] > h + 2 * edge and c.shape[1] > w + 2 * edge:
            c = c[edge:c.shape[0] - edge, edge:c.shape[1] - edge]
        if c.shape != (h, w):
            c = cv2.resize(c, (w, h), interpolation=cv2.INTER_AREA)
    return c


_PREVIEW_CACHE: dict[tuple, _Layers] = {}
_PREVIEW_CACHE_LOCK = threading.Lock()                    # previews of two datasets may render at once (each dataset's own are serialised by the Session)



def preview_jpeg(session_dir: str, stack_meta: dict, params: dict, max_side: int = 1600, checkpoint=None) -> bytes:
    """The preview of the best state on disk (starless + stars, else linear, else the stack) as JPEG bytes: the SAME finishing chain as the export (``pro.Finisher``, the
    professional workflow of research/pro-workflow.md: Siril ``ght`` two-pass stretch, palette, ``clahe`` under a mask, ``satu``, Seti Star Stretch as ``mtf``, screen
    recombination) on the same data with the same parameters, at the export's resolution (reduced to ``max_side`` only at the end).  Only the external AI steps are left
    out: the preview is "without the AI noise reduction of the stretched image (NoiseXTerminator / GraXpert)", which the export runs at step 3.

    The loaded layers keep a ``pro.StepMemo``: a step whose input and settings are those of an earlier preview is taken from it, so moving one
    slider re-runs the chain from the first step that setting reaches.  ``checkpoint``: called between and during the steps; it raises to abandon
    the render (a newer preview was asked for)."""
    p = {**DEFAULTS, **(params or {})}
    key = (session_dir, p["star_separation"]) + tuple(
        os.path.getmtime(_p(session_dir, f)) if os.path.exists(_p(session_dir, f)) else 0
        for f in ("stack.fits", "linear.fits", "starless.fits", "stars.fits", "starnet_meta.json"))
    with _PREVIEW_CACHE_LOCK:
        layers = _PREVIEW_CACHE.get(key)
    if layers is None:
        layers = _Layers(session_dir, p, None)           # full resolution: the noise statistics and the colour resolution are those of the export
        layers.memo = pro.StepMemo()
        with _PREVIEW_CACHE_LOCK:
            _PREVIEW_CACHE.clear()                         # one dataset's layers at a time (memory)
            _PREVIEW_CACHE[key] = layers
    work = _p(session_dir, "process", "preview")
    os.makedirs(work, exist_ok=True)
    turn = export_mod.rotation(p.get("rotation"))                     # checked before the render: a bad value fails fast
    img, _ = _render(layers, p, _dual_band(stack_meta or {}, layers.header), external=False, work=work, checkpoint=checkpoint,
                     memo=layers.memo, measure_steps=False)
    return export_mod.jpeg_bytes(export_mod.orient(export_mod.display_image(img, export_mod.bottom_up(layers.header)), turn), 88, max_side)


def _render(layers: _Layers, p: dict, dual: bool, external: bool, work: str, sp: dict | None = None, steps: _Steps | None = None,
            tick=None, pictures: bool = False, checkpoint=None, memo=None, measure_steps: bool = True) -> tuple[np.ndarray, dict]:
    """The finishing chain on the loaded layers: ``pro.Finisher`` (``external``: with the AI noise reduction of the stretched image; ``checkpoint``
    without ``steps``, ``memo`` / ``measure_steps``: see ``pro.Finisher``)."""
    base, stars = layers.base, layers.stars
    if str(p.get("stretch_method")) in ("mtf", "asinh", "log"):      # the old numpy statistical stretches are gone: the default recipe runs
        p = {**p, "stretch_method": DEFAULTS["stretch_method"]}
    fin = pro.Finisher(work, layers.header, p, dual, external=external, progress=(steps.sub if steps else None), checkpoint=(steps.checkpoint if steps else checkpoint), tick=tick,
                       device=_device_gpu(sp), steps=steps, keep_pictures=pictures, coverage=layers.coverage, memo=memo, measure_steps=measure_steps,
                       ha_leak=getattr(layers, "ha_leak", None), sii=getattr(layers, "sii", None))
    img, info = fin.run(base, stars)
    info["star_layer"] = "separate" if stars is not None else "none"
    info["palette"] = fin.palette_name() if dual else "natural"
    return img, info


def _superres_final(img: np.ndarray, sp: dict | None, work: str, steps, info: dict) -> np.ndarray | None:
    """Cosmic Clarity Super-Resolution 2 / 3 / 4x (``superres_method`` cosmic_clarity at stack time, factor from ``scale``) on the finished image: its models keep the
    flux on a stretched image (1.00 on Sh2-131), while on this pipeline's linear data the script's own stretch / unstretch round trip lost a quarter of it (0.75).  The
    stack was integrated at 1x (workflow.decide_resampling).  None when not asked or when it cannot run (recorded)."""
    f = cc_superres_factor(sp)
    if not f:
        return None
    t0 = time.time()
    if f not in CC_SUPERRES_SCALES:
        note = f"Cosmic Clarity has 2x / 3x / 4x super-resolution models; scale {f:g} was chosen: not enlarged"
        steps.add("super-resolution", "cosmic clarity superres", "unavailable", note=note)
        info["superres"] = {"tool": "cosmic clarity superres", "factor": f, "status": "unavailable", "note": note}
        return None
    h0, w0 = img.shape[1:]
    try:
        out, m = tools.cosmic_clarity.run("superres", img, ["--scale", str(f)], work=work, device=_device_gpu(sp), progress=steps.sub, checkpoint=steps.checkpoint)
        if out.shape[1:] != (h0 * f, w0 * f):
            raise ToolError("cosmic clarity superres", f"output {out.shape[2]}x{out.shape[1]} is not {f} x {w0}x{h0}")
        info["superres"] = {"tool": "cosmic clarity superres", "factor": f, "from": [w0, h0], "to": [w0 * f, h0 * f], "command": m["command"],
                            "backend": m.get("backend"), "device": m.get("device"), "seconds": round(time.time() - t0, 1)}
        steps.add("super-resolution", "cosmic clarity superres", seconds=time.time() - t0, factor=f, size=f"{w0 * f}x{h0 * f}", command=m["command"])
        return np.clip(out, 0, 1).astype(np.float32)
    except Cancelled:
        raise
    except (ToolUnavailable, ToolError) as e:
        steps.add("super-resolution", "cosmic clarity superres", "unavailable" if isinstance(e, ToolUnavailable) else "failed", time.time() - t0, note=str(e))
        info["superres"] = {"tool": "cosmic clarity superres", "factor": f, "status": "failed", "note": str(e)[:300]}
        return None


def _chain_record(info: dict) -> list[dict]:
    """The chain's steps for the sidecar: command lines verbatim, parameters, levels after the step, the picture saved for it."""
    out = []
    for r in info.get("chain") or []:
        out.append({k: v for k, v in r.items() if k in ("n", "step", "tool", "status", "seconds", "commands", "params", "levels", "picture", "note", "source",
                                                         "ratio_before", "ratio_after", "needed", "command")})
    return out


def export(session_dir: str, stack_meta: dict, params: dict, export_opts: dict | None = None, progress=None,
           checkpoint=None) -> dict:
    """The final render and the files: ``{"jpg", "tif", "json", "size"}`` (api-contract "Outputs")."""
    opts = {"quality": 95, "upscale": 1.0, "tiff": True}
    opts.update({k: v for k, v in (export_opts or {}).items() if v is not None})
    given = params or {}
    p = {**DEFAULTS, **given}
    turn = export_mod.rotation(p.get("rotation"))                     # checked before the render: a bad value fails fast
    meta = stack_meta or _load_json(_p(session_dir, "stack_meta.json"))
    steps = _Steps(2, progress, checkpoint)
    t_all = time.time()
    steps.begin("Stretching")
    layers = _Layers(session_dir, p)
    dual = _dual_band(meta, layers.header)
    work = _p(session_dir, "process", "finish")
    os.makedirs(work, exist_ok=True)
    sp = (meta.get("params") or {}) if isinstance(meta, dict) else {}

    def tick(name):
        steps.sub(msg=f"Finishing ({name.lower()})")

    t0 = time.time()
    img, info = _render(layers, p, dual, external=True, work=work, sp=sp, steps=steps, tick=tick, pictures=True)
    info["render_seconds"] = round(time.time() - t0, 1)
    steps.begin("Exporting")
    gate_report = None
    if True:
        try:
            sm = layers.starnet.get("stars") or {}
            level = float(pro.mtf_balance(pro.star_stretch_m(float(p.get("star_stretch", pro.STAR_STRETCH))), 5.0 * float(sm["sky_noise"]))) if sm.get("sky_noise") else None
            lin_n = finish.count_stars(layers.stars, float(sm["sky_noise"]))[0] if layers.stars is not None and sm.get("sky_noise") else sm.get("count")
            sl_gate = info.get("starless_delivered", info.get("starless"))           # in the picture's own levels (pro.Finisher.delivered_starless)
            gate_report = gates.compute(img, starless=sl_gate if layers.stars is not None and p["star_reduction"] < 1.0 else None,
                                        linear_star_count=lin_n, star_level=level, linear_stars=layers.stars, linear_noise=sm.get("sky_noise"),
                                        linear_base=layers.base, remapped=dual and info["palette"] in pro.REMAPPED_PALETTES)
            print(gates.format_gates(gate_report), flush=True)
            fitsio.write_rgb(_p(work, "finish.fits"), img, layers.header)
        except Exception as e:                                           # noqa: BLE001  the gates never stop an export
            gate_report = {"error": str(e)}
    superres = _superres_final(img, sp, work, steps, info)
    if superres is not None:
        img = superres
    disp = export_mod.orient(export_mod.display_image(img, export_mod.bottom_up(layers.header)), turn)    # the gates above measured the picture as shot
    lum = finish.sample(finish.luminance(layers.base))
    restore_meta = _load_json(_p(session_dir, "restore_meta.json"))
    chain = _chain_record(info)
    linear_info = {
        "source": os.path.basename(layers.src), "star_layer": info.get("star_layer"), "star_removal": layers.starnet.get("tool", "none"),
        "star_removal_stage": layers.starnet.get("stage", "none"), "restoration": restore_meta.get("name", "none (stack only)"), "restore_created": restore_meta.get("created"),
        "palette": info.get("palette"), "dual_band": dual, "stretch": info.get("stretch"), "highlights": info.get("highlights"),
        "chain": chain, "gates": gate_report, "pictures": _p(work, "steps"),
        "noise_ref": round(finish.lower_half_sigma(lum), 6), "crop": meta.get("crop"), "rotation_cw_deg": turn,
        "steps": steps.records, "render_seconds": info["render_seconds"], "seconds": round(time.time() - t_all, 1),
        "siril_tools": sorted({r["tool"] for r in steps.records if r["status"] == "done"}),
    }
    if info.get("superres"):
        linear_info["superres"] = info["superres"]
    ignored = sorted(k for k in given if k in IGNORED_KEYS or (k not in DEFAULTS and k not in EXTRA_KEYS))
    files = export_mod.write_outputs(session_dir, disp, meta=meta, params_full=p, linear_info=linear_info,
                                     quality=int(opts["quality"]), upscale=float(opts["upscale"] or 1.0),
                                     tiff=bool(opts["tiff"]), ignored=ignored)
    return files


# =========================================================================== auto-finish

def autofinish(session_dir: str, stack_meta: dict, params: dict, progress=None, checkpoint=None) -> dict:
    """Tune the processing settings from measurements of the image (autofinish.py): ``{"params", "report"}``,
    also written to ``autofinish.json``."""
    from . import autofinish as af
    return af.run(session_dir, stack_meta or {}, params or {}, progress, checkpoint)


# =========================================================================== dev entry point

def main(argv: list[str] | None = None) -> int:
    """``python -m sirilpipe.post --session DIR [--steps restore,stars,autofinish,export] [--device cpu]``"""
    import argparse
    ap = argparse.ArgumentParser(description="Run the post-stack stages on a session folder")
    ap.add_argument("--session", required=True)
    ap.add_argument("--steps", default="restore,stars,autofinish,export")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--params", default="{}", help="JSON object of processing params")
    args = ap.parse_args(argv)
    d = os.path.abspath(args.session)
    meta = _load_json(_p(d, "stack_meta.json"))
    sp = {**(meta.get("params") or {}), "device": args.device}
    params = json.loads(args.params)
    t_start = time.time()

    def progress(i, n, msg):
        print(f"[{time.time() - t_start:7.1f}s] {i}/{n} {msg}", flush=True)

    steps = args.steps.split(",")
    out: dict = {}
    if "restore" in steps:
        out["restore"] = restore(d, meta, sp, params, progress)
    if "stars" in steps:
        out["stars"] = remove_stars(d, meta, params, sp, progress)
    if "autofinish" in steps:
        af = autofinish(d, meta, params, progress)
        params = af["params"]
        out["autofinish"] = af["report"].get("summary", "ok")
    if "export" in steps:
        out["export"] = export(d, meta, params, {}, progress)
    print(json.dumps(out, indent=1, default=export_mod._json_default)[:6000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
