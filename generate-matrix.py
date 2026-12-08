#!/usr/bin/env python
# ruff: noqa: D205, ERA001, FIX002, TD002, TD003

"""
Generate a test matrix based on Django's supported Python and database
versions.
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
import sys
from copy import deepcopy
from os import environ
from pathlib import Path
from typing import TYPE_CHECKING, NotRequired, TypedDict

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

MatrixItem = TypedDict(
    "MatrixItem",
    {
        "name": str,
        "python-version": str,
        "db-type": str,
        "db-name": str,
        "db-version": NotRequired[str],
        "geospatial": bool,
        "env": dict[str, str],
    },
)


class DatabaseInfo(TypedDict):
    """Information about a database supported by Django."""

    # Database's name (for labeling matrix items).
    name: str

    # Known database versions (in the form parsed from docs_re, if provided).
    known_versions: list[str]

    # Name of django-docker-box environment variable for this DB's version.
    env_var: NotRequired[str]

    # Regular expression whose first matching group will extract the minimum
    # supported DB version from DOCS_DATABASES_REF in Django's docs.
    docs_re: NotRequired[str]

    # Additional post-processing to modify, filter, or expand matrix items.
    # If supplied, must yield all desired variations on the matrix item arg.
    transform: NotRequired[Callable[[MatrixItem], Iterator[MatrixItem]]]


# Path to the django/django source file where "docs_re" can be matched.
DOCS_DATABASES_REF = "docs/ref/databases.txt"


# Map Oracle marketing versions to ORACLE_VERSION values for django-docker-box.
# https://container-registry.oracle.com/ords/ocr/ba/database/free.
ORACLE_IMAGE_VERSIONS = {
    # "19c": "19.3.0.0",  # No free image released.
    # "21c": "21.3.0.0",  # Only available as Express Edition.
    "23ai": "23.9.0.0",
    "26ai": "23.26.4.0",
}


def convert_oracle_image_id(item: MatrixItem) -> Iterator[MatrixItem]:
    """Set env["ORACLE_VERSION"] corresponding to the marketing db-version.

    Filter out versions that don't have django-docker-box compatible images.
    """
    if not item["db-type"].startswith("oracle"):
        msg = f"convert_oracle_image_id isn't for db-type={item['db-type']!r}"
        raise ValueError(msg)
    try:
        image_version = ORACLE_IMAGE_VERSIONS[item["db-version"]]
    except KeyError:
        # Skip db-versions that don't work with django-docker-box.
        pass
    else:
        item["env"]["ORACLE_VERSION"] = image_version
        yield item


# Map PostgreSQL version to supported PostGIS versions.
# https://postgis.net/development/compatibility/.
SUPPORTED_POSTGIS_VERSIONS: dict[str, list[str]] = {
    "14": ["3.2", "3.3", "3.4", "3.5", "3.6", "3.7"],
    "15": ["3.3", "3.4", "3.5", "3.6", "3.7"],
    "16": ["3.4", "3.5", "3.6", "3.7"],
    "17": ["3.5", "3.6", "3.7"],
    "18": ["3.6", "3.7"],
    "19": ["3.7"],
}


def expand_postgis_versions(item: MatrixItem) -> Iterator[MatrixItem]:
    """Expand PostgreSQL-GIS for supported PostGIS versions."""
    if item["db-type"] == "postgresql-gis":
        for postgis_version in SUPPORTED_POSTGIS_VERSIONS[item["db-version"]]:
            item_ex: MatrixItem = deepcopy(item)
            item_ex["name"] += f", PostGIS {postgis_version}"
            item_ex["env"]["POSTGIS_VERSION"] = postgis_version
            yield item_ex
    else:
        yield item


# known_versions covers Django 5.2 and later.
DATABASES: dict[str, DatabaseInfo] = {
    "mariadb": {
        "name": "MariaDB",
        "known_versions": ["10.5", "10.11", "11.4", "11.8", "12.3", "13.1"],
        "docs_re": r"Django supports MariaDB (\d+\.\d+) and higher",
        "env_var": "MARIADB_VERSION",
    },
    "mysql": {
        "name": "MySQL",
        "known_versions": ["8.0", "8.4", "9.7", "26.10"],
        "docs_re": r"Django supports MySQL (\d+\.\d+) and higher",
        "env_var": "MYSQL_VERSION",
    },
    "oracle": {
        "name": "Oracle",
        "known_versions": ["19c", "21c", "23ai", "26ai"],
        "docs_re": (
            r"Django supports `Oracle Database Server`_"
            r" versions (\d+[a-z]{1,2}) and higher"
        ),
        "transform": convert_oracle_image_id,  # Sets ORACLE_VERSION env_var.
    },
    "postgresql": {
        "name": "PostgreSQL",
        "known_versions": ["14", "15", "16", "17", "18", "19"],
        "docs_re": r"Django supports PostgreSQL (\d+) and higher",
        "env_var": "POSTGRESQL_VERSION",
        "transform": expand_postgis_versions,
    },
    "sqlite": {
        "name": "SQLite",
        # django-docker-box does not currently support SQLite version control.
        # All SQLite testing is on the latest 3.x.
        "known_versions": ["3"],
    },
}


def version_tuple(version: str) -> tuple:
    """Convert a version string to a comparable tuple.

    This is meant to work with all types of database version strings. Resulting
    tuples are only meaningfully comparable when generated from similar version
    schemes.

    >>> version_tuple("10.6")
    (10, 6)
    >>> version_tuple("13")
    (13,)
    >>> version_tuple("26ai")  # Oracle
    (26, "ai")
    >>> version_tuple("3.15b2-local")
    (3, 15, "b", 2, "local")
    """
    parts = re.findall(r"\d+|[a-zA-Z]+", version)
    return tuple(int(part) if part.isdigit() else part.lower() for part in parts)


def get_supported_db_versions(db: str, django_path: Path) -> list[str]:
    """Return the versions of db supported by this version of Django.

    Parse the docs database references file to determine the minimum supported
    version of db, and then expand to all known versions greater than or equal
    to that.
    """
    # TODO: Rather than parsing docs, add to Django project metadata somehow.
    db_info = DATABASES[db]
    docs_re = db_info.get("docs_re")
    db_versions = db_info["known_versions"]
    if docs_re is None:
        return db_versions

    docs_path = django_path / DOCS_DATABASES_REF
    try:
        docs_source = docs_path.read_text()
    except FileNotFoundError as error:
        msg = f"Could not find {DOCS_DATABASES_REF} in {django_path}"
        raise FileNotFoundError(msg) from error

    match = re.search(docs_re, docs_source)
    if match is None:
        msg = f"Could not find supported versions for {db} from {docs_path}"
        raise ValueError(msg)

    min_version = match.group(1)
    min_version_tuple = version_tuple(min_version)
    return [
        version
        for version in db_versions
        if version_tuple(version) >= min_version_tuple
    ]


def get_supported_python_versions(django_path: Path) -> list[str]:
    """Return the Python versions supported by this version of Django.

    Parse trove classifiers from pyproject.toml to identify supported versions.
    """
    # TODO: Better approach? (toml parser, or access built project metadata?)
    pyproject_path = django_path / "pyproject.toml"
    try:
        pyproject_source = pyproject_path.read_text()
    except FileNotFoundError as error:
        msg = f"Could not find pyproject.toml in {django_path}"
        raise FileNotFoundError(msg) from error

    matches = re.findall(
        r"Programming Language :: Python :: (\d+\.\d+)", pyproject_source
    )
    if not matches:
        msg = (
            "Could not find 'Programming Language :: Python' classifiers in"
            f" {pyproject_path}"
        )
        raise ValueError(msg)
    return matches


def generate_matrix(django_path: Path) -> Iterator[MatrixItem]:
    """Yield test matrix items for the version of Django on django_path."""
    py_versions = get_supported_python_versions(django_path)
    db_types = DATABASES.keys()
    db_types_versions = [
        (db_type, db_version)
        for db_type in db_types
        for db_version in get_supported_db_versions(db_type, django_path)
    ]
    gis_options = [False, True]
    for py_version, (db_type, db_version), gis_enabled in itertools.product(
        py_versions, db_types_versions, gis_options
    ):
        db_info = DATABASES[db_type]
        db_name = db_info["name"]
        db_env_var = db_info.get("env_var")
        name = ", ".join(
            filter(
                lambda x: x != "",
                [
                    f"Python {py_version}",
                    f"{db_name} {db_version}",
                    "Geospatial" if gis_enabled else "",
                ],
            )
        )
        matrix_item: MatrixItem = {
            "name": name,
            "python-version": py_version,
            "db-type": db_type,
            "db-name": db_name,
            "db-version": db_version,
            "geospatial": gis_enabled,
            "env": {},
        }
        if gis_enabled:
            matrix_item["db-type"] = f"{db_type}-gis"
            matrix_item["env"]["TEST_ARGS"] = "gis_tests"
        matrix_item["env"].update(
            {
                "DB_TYPE": matrix_item["db-type"],
                "PYTHON_VERSION": matrix_item["python-version"],
            }
        )
        if db_env_var:
            matrix_item["env"][db_env_var] = db_version

        if "transform" in db_info:
            yield from db_info["transform"](matrix_item)
        else:
            yield matrix_item


def main(argv: list[str]) -> None:
    """Run the script."""
    default_django_path = environ.get("DJANGO_PATH") or "../django"
    parser = argparse.ArgumentParser(
        prog=argv[0],
        description="Generate Django test version matrix",
    )
    parser.add_argument(
        "--django-path",
        type=Path,
        help="Path to Django source directory (default from DJANGO_PATH env)",
        metavar="PATH",
        default=default_django_path,
    )
    parser.add_argument(
        "--output",
        "-o",
        help="Output file path (default stdout)",
        type=argparse.FileType(mode="w", encoding="UTF-8"),
        default=sys.stdout,
    )
    parser.add_argument(
        "--compact",
        action="store_true",
        help="Output JSON in compact format",
    )
    args = parser.parse_args(argv[1:])

    django_path = args.django_path.resolve()
    if not django_path.is_dir():
        msg = f"Could not find Django source directory in {django_path}"
        raise FileNotFoundError(msg)

    matrix = list(generate_matrix(django_path))
    sys.stderr.write(f"{argv[0]}: full matrix has {len(matrix)} items\n")
    json.dump(
        matrix,
        args.output,
        **(
            {
                "separators": (",", ":"),
            }
            if args.compact
            else {
                "indent": 2,
            }
        ),
    )


if __name__ == "__main__":
    main(sys.argv)
