
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

REPO_DIR = (
    PROJECT_ROOT
    / "external"
    / "DoseRAD2026-geant4-dose-sim"
)

SOURCE_FILE = (
    REPO_DIR
    / "docker"
    / "software"
    / "g4simulator"
    / "src"
    / "DICOMphantom.cc"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "reference"
    / "doserad2026_geant4_materials.json"
)

NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"


ELEMENT_RE = re.compile(
    r'G4Element\s*\*\s*el(?P<variable>\w+)'
    r'\s*=\s*new\s+G4Element\s*\('
    r'\s*name\s*=\s*"[^"]+"'
    r'\s*,\s*symbol\s*=\s*"(?P<symbol>[^"]+)"',
    re.S,
)


MATERIAL_RE = re.compile(
    r'G4Material\s*\*\s*(?P<variable>\w+)'
    r'\s*=\s*new\s+G4Material\s*\('
    r'\s*"(?P<name>[^"]+)"'
    r'\s*,\s*density\s*=\s*(?P<density>' + NUMBER + r')'
    r'\s*\*\s*g\s*/\s*cm3'
    r'\s*,\s*numberofElements\s*=\s*(?P<count>\d+)'
    r'\s*\)\s*;'
    r'(?P<body>.*?)'
    r'(?=G4Material\s*\*|\Z)',
    re.S,
)


ORDER_RE = re.compile(
    r'fOriginalMaterials\s*\.push_back\s*\(\s*(\w+)\s*\)\s*;'
)


def parse_hu_interval(name: str):
    """Decode the signed HU limits encoded in material names."""
    if not name.startswith("HU"):
        return None

    parts = name[2:].split("to")

    if len(parts) != 2:
        return None

    def parse_bound(value):
        negative = value.startswith("_")
        value = value.lstrip("_")
        number = int(value)
        return -number if negative else number

    return parse_bound(parts[0]), parse_bound(parts[1])


def get_git_revision():
    try:
        result = subprocess.run(
            ["git", "-C", str(REPO_DIR), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()
    except (subprocess.SubprocessError, FileNotFoundError):
        return "unknown"


def main():
    if not SOURCE_FILE.exists():
        raise FileNotFoundError(
            f"Geant4 material source not found:\n{SOURCE_FILE}\n"
            "Clone the DoseRAD2026 repository first."
        )

    source = SOURCE_FILE.read_text(encoding="utf-8")

    # Extract element variable -> chemical symbol.
    elements = {
        match.group("variable"): match.group("symbol")
        for match in ELEMENT_RE.finditer(source)
    }

    # Extract material definitions.
    materials = {}

    for match in MATERIAL_RE.finditer(source):
        variable = match.group("variable")
        name = match.group("name")
        body = match.group("body")

        fractions = {}

        element_pattern = re.compile(
            rf'{re.escape(variable)}\s*->\s*AddElement\s*'
            rf'\(\s*el(\w+)\s*,\s*({NUMBER})\s*\)\s*;'
        )

        for element_match in element_pattern.finditer(body):
            element_variable = element_match.group(1)
            fraction = float(element_match.group(2))

            if element_variable not in elements:
                raise ValueError(
                    f"Unknown element variable: el{element_variable}"
                )

            symbol = elements[element_variable]
            fractions[symbol] = fraction

        ionisation_pattern = re.compile(
            rf'{re.escape(variable)}\s*->\s*GetIonisation\s*'
            rf'\(\s*\)\s*->\s*SetMeanExcitationEnergy\s*'
            rf'\(\s*({NUMBER})\s*\*\s*eV\s*\)\s*;'
        )

        ionisation_match = ionisation_pattern.search(body)

        hu_interval = parse_hu_interval(name)

        materials[variable] = {
            "name": name,
            "hu_min": hu_interval[0] if hu_interval else None,
            "hu_max": hu_interval[1] if hu_interval else None,
            "nominal_density_g_cm3": float(
                match.group("density")
            ),
            "declared_element_count": int(match.group("count")),
            "elemental_mass_fractions": fractions,
            "mean_excitation_energy_eV": (
                float(ionisation_match.group(1))
                if ionisation_match else None
            ),
            "fraction_sum": sum(fractions.values()),
        }

    # Preserve the material IDs assigned by Geant4.
    material_order = ORDER_RE.findall(source)

    if not materials:
        raise RuntimeError("No material definitions were extracted.")

    if not material_order:
        raise RuntimeError(
            "Could not extract fOriginalMaterials ordering."
        )

    missing = [
        variable
        for variable in material_order
        if variable not in materials
    ]

    if missing:
        raise RuntimeError(
            f"Material definitions missing from source: {missing}"
        )

    ordered_materials = []

    for material_id, variable in enumerate(material_order):
        item = materials[variable].copy()

        item["material_id"] = material_id
        item["source_variable"] = variable

        ordered_materials.append(item)

    # Include any definitions not present in the original-material list.
    unlisted = [
        item
        for variable, item in materials.items()
        if variable not in material_order
    ]

    payload = {
        "source": {
            "repository": (
                "https://github.com/DoseRAD2026/geant4-dose-sim"
            ),
            "source_file": (
                "docker/software/g4simulator/src/DICOMphantom.cc"
            ),
            "git_revision": get_git_revision(),
        },
        "description": (
            "Extracted Geant4 HU-dependent material definitions. "
            "Nominal densities are source values; actual voxel "
            "densities are separately assigned during phantom "
            "construction."
        ),
        "element_symbols": elements,
        "material_count": len(ordered_materials),
        "materials": ordered_materials,
        "unlisted_material_definitions": unlisted,
    }

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    OUTPUT_FILE.write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )

    print("=" * 65)
    print("DoseRAD2026 Geant4 material extraction")
    print("=" * 65)

    print(f"Source:             {SOURCE_FILE}")
    print(f"Output:             {OUTPUT_FILE}")
    print(f"Git revision:       {payload['source']['git_revision']}")
    print(f"Element definitions:{len(elements):>6}")
    print(f"Material definitions:{len(materials):>5}")
    print(f"Ordered materials:  {len(ordered_materials)}")
    print(f"Unlisted materials: {len(unlisted)}")

    missing_i = [
        m["name"] for m in ordered_materials
        if m["mean_excitation_energy_eV"] is None
    ]

    incorrect_counts = [
        m["name"] for m in ordered_materials
        if len(m["elemental_mass_fractions"])
        != m["declared_element_count"]
    ]

    incorrect_sums = [
        (m["name"], m["fraction_sum"])
        for m in ordered_materials
        if abs(m["fraction_sum"] - 1.0) > 1e-3
    ]

    print(f"\nMissing I-values:   {len(missing_i)}")
    print(f"Element-count errors: {len(incorrect_counts)}")
    print(f"Fraction-sum errors:  {len(incorrect_sums)}")

    if missing_i:
        print("Materials missing I-values:", missing_i)

    if incorrect_counts:
        print("Materials with element-count errors:", incorrect_counts)

    if incorrect_sums:
        print("Materials with fraction-sum errors:", incorrect_sums)

    print("\nHigh-HU material definitions:")

    for material in ordered_materials:
        if material["hu_min"] is not None:
            if material["hu_min"] >= 1500:
                print(
                    f"  {material['name']:20s} "
                    f"HU=[{material['hu_min']}, "
                    f"{material['hu_max']}] "
                    f"I={material['mean_excitation_energy_eV']} eV"
                )

    print("\nExtraction completed.")


if __name__ == "__main__":
    main()
