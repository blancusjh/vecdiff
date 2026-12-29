"""Nonspherical lenses: both routes against the Maxwell reference, by size.

Writes validation/reference_data/nonspherical_lenses.json. About seven minutes on
four cores, most of them in the references at R = 160 wavelengths.
"""

import json
from pathlib import Path

from vecdiff_validation.nonspherical import LENSES, compare, compare_freeform

SPECTRAL = (10, 20, 40, 80)
EIKONAL = (10, 20, 40, 80, 160)
FREEFORM = (10, 20, 40, 80)


def run():
    path = Path(__file__).resolve().parent / "reference_data/nonspherical_lenses.json"
    rows, freeform = [], []

    def save():
        record = dict(
            errors="relative L2 of complex E, H on a disc holding the whole beam",
            index=1.5,
            waist_over_R=0.2,
            lenses=rows,
            freeform_eikonal_against_spectral=freeform,
        )
        path.write_text(json.dumps(record, indent=1) + "\n")

    for R in sorted({*SPECTRAL, *EIKONAL}):
        routes = [
            name
            for name, sizes in (("spectral", SPECTRAL), ("eikonal", EIKONAL))
            if R in sizes
        ]
        for name in LENSES:
            rows.append(compare(name, R, routes))
            print(json.dumps(rows[-1]), flush=True)
            save()
        if R in FREEFORM:
            freeform.append(compare_freeform(R))
            print(json.dumps(freeform[-1]), flush=True)
            save()


if __name__ == "__main__":
    run()
