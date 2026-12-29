"""Seconds and gigabytes the meridian takes through a chain of lenses.

Weak lenses in a row carry a Gaussian beam of a given waist; the aperture the
rays need is about six waists across. Each row runs in its own process, so its
peak memory is its own:

    python validation/meridian_cost.py                 # the table of the docs
    python validation/meridian_cost.py 16 1000 1e-6    # surfaces, waist, tolerance

The error is that of the last field against the same chain at the strictest
tolerance, on a line across the beam.
"""

import json
import resource
import subprocess
import sys
from time import perf_counter

import numpy as np
import vecdiff as vd

ROWS = [
    (4, 1000, None),
    (16, 1000, None),
    (16, 1000, 1e-6),
    (16, 1000, 1e-3),
    (8, 10_000, None),
    (8, 10_000, 1e-6),
    (8, 10_000, 1e-3),
    (2, 100_000, 1e-6),
]


def chain(surfaces, waist):
    """The lenses, the beam and the line on which the last field is read."""
    air, glass = vd.media.air, vd.media.Dielectric(1.5, "glass")
    radius, width, elements = 36 * waist, 3 * waist, []
    for index in range(surfaces):
        frame = vd.geometry.Frame([0, 0, index * width])
        bend = radius if index % 4 in (0, 3) else -radius
        media = (air, glass) if index % 2 == 0 else (glass, air)
        surface = vd.surfaces.SphericalCap(bend, frame)
        elements.append(vd.system.Refraction(surface, *media))
    beam = vd.fields.PlaneBeam(
        vd.fields.profiles.Gaussian(waist),
        vd.fields.polarization.x,
        wavelength0=1.0,
        region=air,
        frame=vd.geometry.Frame([0, 0, -width]),
    )
    r = np.linspace(0, 1.5 * waist, 61)
    line = np.c_[r, 0 * r, np.full(61, surfaces * width)]
    return vd.system.OpticalSystem(*elements), beam, vd.sampling.PointGrid(line)


def measure(surfaces, waist, tolerance):
    system, beam, line = chain(surfaces, waist)
    before = perf_counter()
    propagator = vd.propagation.Propagator(system, tolerance=tolerance, keep="last")
    field = propagator(beam).electric(line).values
    seconds = perf_counter() - before
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux gives kilobytes, macOS bytes.
    gigabytes = peak / (1e9 if sys.platform == "darwin" else 1e6)
    error = 0.0
    if tolerance is not None:
        strict = vd.propagation.Propagator(system)(beam).electric(line).values
        error = float(np.linalg.norm(field - strict) / np.linalg.norm(strict))
    return {"seconds": seconds, "gigabytes": gigabytes, "error": error}


def main(rows):
    print("| Surfaces | Waist | Tolerance | Time | Peak memory | Difference |")
    print("|---|---|---|---|---|---|")
    for surfaces, waist, tolerance in rows:
        call = [sys.executable, __file__, "--row", str(surfaces), str(waist)]
        out = subprocess.run(
            [*call, str(tolerance)], check=True, capture_output=True, text=True
        )
        row = json.loads(out.stdout)
        difference = "" if tolerance is None else f"{row['error']:.0e}"
        print(
            f"| {surfaces} | {waist:g} λ0 | {tolerance} | {row['seconds']:.1f} s | "
            f"{row['gigabytes']:.2f} GB | {difference} |",
            flush=True,
        )


def parsed(words):
    tolerance = None if words[2] == "None" else float(words[2])
    return int(words[0]), float(words[1]), tolerance


if __name__ == "__main__":
    if sys.argv[1:2] == ["--row"]:
        print(json.dumps(measure(*parsed(sys.argv[2:5]))))
    else:
        main([parsed(sys.argv[1:4])] if len(sys.argv) == 4 else ROWS)
