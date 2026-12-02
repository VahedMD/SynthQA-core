
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MATERIAL_PATH = (
    PROJECT_ROOT
    / "data"
    / "reference"
    / "doserad2026_geant4_materials.json"
)


def describe(value, indent=0, max_items=4):
    prefix = " " * indent

    if isinstance(value, dict):
        print(f"{prefix}dict ({len(value)} keys)")
        for key, item in list(value.items())[:max_items]:
            print(f"{prefix}  {key}: ", end="")
            describe(item, indent + 4, max_items)
    elif isinstance(value, list):
        print(f"list ({len(value)} items)")
        for index, item in enumerate(value[:max_items]):
            print(f"{prefix}  [{index}]: ", end="")
            describe(item, indent + 4, max_items)
    else:
        print(f"{type(value).__name__}: {value}")


def main():
    with MATERIAL_PATH.open("r", encoding="utf-8") as f:
        data = json.load(f)

    print("=" * 70)
    print("DoseRAD2026 Geant4 material reference")
    print("=" * 70)

    print("\nTop-level structure:")
    describe(data)

    print("\nTop-level keys:")
    if isinstance(data, dict):
        print(list(data.keys()))

    print("\nPotential material/configuration files:")
    search_roots = [
        PROJECT_ROOT / "configs",
        PROJECT_ROOT / "data" / "reference",
    ]

    for root in search_roots:
        if not root.exists():
            continue

        for path in sorted(root.rglob("*")):
            if path.is_file() and path.suffix.lower() in {
                ".json", ".yaml", ".yml", ".csv"
            }:
                name = path.name.lower()
                if any(term in name for term in (
                    "material", "proton", "density", "hu"
                )):
                    print(path.relative_to(PROJECT_ROOT))


if __name__ == "__main__":
    main()
