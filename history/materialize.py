"""Собрать отдельный вариант исторического ранкера из сохранённых модулей."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent


def materialize(name, output, catalog):
    lineage = []
    while name != "base":
        lineage.append(name)
        name = catalog[name]["parent"]

    output.mkdir(parents=True, exist_ok=True)
    target = output / "avito_ranker"
    if target.exists():
        raise FileExistsError(f"Пакет уже существует: {target}")
    with TemporaryDirectory(dir=output) as tmp:
        package = Path(tmp) / "avito_ranker"
        shutil.copytree(
            ROOT / "base" / "avito_ranker", package, ignore=shutil.ignore_patterns("__pycache__")
        )
        for version in reversed(lineage):
            changes = catalog[version]
            for filename in changes["remove"]:
                (package / filename).unlink()
            for filename in changes["replace"]:
                shutil.copyfile(ROOT / "variants" / version / filename, package / filename)
        package.rename(target)
    return target


def main():
    catalog = json.loads((ROOT / "variants.json").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", nargs="?", choices=["base", *catalog])
    parser.add_argument("--list", action="store_true", help="Показать доступные варианты")
    parser.add_argument("--output", type=Path, help="Каталог для пакета avito_ranker")
    args = parser.parse_args()
    if args.list:
        print("\n".join(["base", *catalog]))
    elif args.name and args.output:
        print(materialize(args.name, args.output, catalog))
    else:
        parser.error("Укажите --list либо имя варианта и --output")


if __name__ == "__main__":
    main()
