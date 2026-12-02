
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

REPO_DIR = (
    PROJECT_ROOT
    / "external"
    / "DoseRAD2026-geant4-dose-sim"
)

KEYWORDS = (
    "MATE_DENS",
    "CT2D",
    "HU4000to4000",
    "HU1600to1620",
    "rspgrid_energy",
    "sprMap",
    "SetMeanExcitationEnergy",
    "SetDensity",
    "density_step",
    "densityStep",
)


def main():
    if not REPO_DIR.exists():
        raise FileNotFoundError(REPO_DIR)

    files = []

    for path in REPO_DIR.rglob("*"):
        if not path.is_file():
            continue

        if path.suffix.lower() not in {
            ".py", ".cc", ".cpp", ".hh", ".h", ".mac", ".txt"
        }:
            continue

        if any(
            part.lower() in {"build", ".git", "__pycache__"}
            for part in path.parts
        ):
            continue

        try:
            lines = path.read_text(
                encoding="utf-8",
                errors="ignore"
            ).splitlines()
        except OSError:
            continue

        matches = [
            i for i, line in enumerate(lines)
            if any(key.lower() in line.lower() for key in KEYWORDS)
        ]

        if matches:
            files.append((path, lines, matches))

    for path, lines, matches in files:
        print("\n" + "=" * 100)
        print(f"FILE: {path.relative_to(REPO_DIR)}")
        print("=" * 100)

        shown = set()

        for index in matches:
            start = max(0, index - 5)
            end = min(len(lines), index + 7)

            for i in range(start, end):
                if i not in shown:
                    print(f"{i + 1:5d}: {lines[i]}")
                    shown.add(i)

            print("-" * 70)

    print("\nInspection completed.")
    print(f"Files containing relevant settings: {len(files)}")


if __name__ == "__main__":
    main()
