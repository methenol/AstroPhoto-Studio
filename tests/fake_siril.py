#!/usr/bin/env python3
"""A stand-in for ``siril-cli -p -r <in> -w <out> -d <dir>``: reads commands from the input pipe, answers on the output pipe
with Siril's status lines.  ``save <name>`` writes a small FITS; ``fail`` and unknown commands are errors; ``slow`` sleeps."""
import os
import sys
import time

a = sys.argv
cin, cout, cwd = a[a.index("-r") + 1], a[a.index("-w") + 1], a[a.index("-d") + 1]
os.chdir(cwd)
out = open(cout, "w")


def say(s):
    out.write(s + "\n")
    out.flush()


loaded = False
with open(cin) as f:
    for line in f:
        cmd = line.strip()
        if not cmd:
            continue
        name = cmd.split()[0]
        say(f"status: starting {name}")
        say(f"log: Running command: {name}")
        if name == "exit":
            say("status: exit")
            break
        if name == "load":
            loaded = True
            say(f"log: Reading FITS: file {cmd.split()[1]}")
            say(f"status: success {name}")
        elif name == "save":
            if not loaded:
                say("log: no image loaded")
                say(f"status: error {name}")
                continue
            import numpy as np
            from astropy.io import fits
            target = cmd.split(None, 1)[1].strip('"') + ".fit"
            yy, xx = np.mgrid[0:64, 0:96]
            img = (0.02 + 0.5 * np.exp(-((xx - 40) ** 2 + (yy - 30) ** 2) / 4.0)).astype(np.float32)
            fits.PrimaryHDU(np.stack([img] * 3)).writeto(target, overwrite=True)
            say(f"log: Saving FITS: file {target}")
            say(f"status: success {name}")
        elif name == "slow":
            time.sleep(float(cmd.split()[1]))
            say(f"status: success {name}")
        elif name in ("stat", "crop", "asinh", "pwd", "cd"):
            say("log: ok")
            say(f"status: success {name}")
        else:
            say(f"log: Unknown command: '{name}' or not implemented yet")
            say(f"status: error {name}")
