"""Nonspherical lenses: both routes against the Maxwell reference.

Writes one record per study in validation/reference_data, or only the studies
named on the command line: ``sizes`` (nonspherical_lenses.json, seven minutes on
four cores), ``indices``, ``oblique`` and ``edges`` (nonspherical_*.json, about
three minutes each).
"""

import json
import sys
from pathlib import Path

from vecdiff_validation.nonspherical import (
    INDICES,
    LENSES,
    compare,
    compare_edges,
    compare_freeform,
)

DATA = Path(__file__).resolve().parent / "reference_data"
SPECTRAL = (10, 20, 40, 80)
EIKONAL = (10, 20, 40, 80, 160)
FREEFORM = (10, 20, 40, 80)
NONSPHERICAL = [name for name in LENSES if name != "ball"]


def record(name, header, studies):
    """Run the (list name, function) pairs, saving after each."""
    rows = {}
    for key, study in studies:
        rows.setdefault(key, []).append(study())
        print(json.dumps(rows[key][-1]), flush=True)
        text = json.dumps({**header, **rows}, indent=1) + "\n"
        (DATA / f"{name}.json").write_text(text)


def sizes():
    studies = []
    for R in EIKONAL:
        routes = ("spectral", "eikonal") if R in SPECTRAL else ("eikonal",)
        for name in LENSES:
            studies.append(("lenses", lambda n=name, R=R, r=routes: compare(n, R, r)))
        if R in FREEFORM:
            key = "freeform_eikonal_against_spectral"
            studies.append((key, lambda R=R: compare_freeform(R)))
    header = dict(
        errors="relative L2 of complex E, H on a disc holding the whole beam",
        index=1.5,
        waist_over_R=0.2,
    )
    record("nonspherical_lenses", header, studies)


def indices():
    studies = [
        ("lenses", lambda n=name, R=R: compare(n, R))
        for R in (10, 20, 40)
        for name in INDICES
    ]
    record("nonspherical_indices", {}, studies)


def oblique():
    studies = [
        ("lenses", lambda n=name, R=R, t=tilt: compare(n, R, tilt=t))
        for R in (10, 20, 40)
        for tilt in (10, 20)
        for name in NONSPHERICAL
    ]
    record("nonspherical_oblique", dict(tilt="degrees"), studies)


def edges():
    studies = [
        ("lenses", lambda n=name, R=R, w=waist: compare_edges(n, R, w))
        for R in (10, 20, 40)
        for waist in (0.25, 0.3, 0.5)
        for name in ("plane-hyperboloid", "thin hyperboloid", "even asphere")
        if R > 10 or name != "thin hyperboloid"  # its rim is under a wavelength
    ]
    record("nonspherical_edges", dict(outside=1.33, index=1.5), studies)


if __name__ == "__main__":
    known = dict(sizes=sizes, indices=indices, oblique=oblique, edges=edges)
    for name in sys.argv[1:] or known:
        known[name]()
