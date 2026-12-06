"""Step 11 guards: the build must stay reproducible. Cheap checks that fail loudly if someone
loosens a pin, floats the base image, or drops a required Make target."""
import os
import pathlib
import re
from importlib import metadata

import pytest

ROOT = pathlib.Path(__file__).parent.parent
REQ_LINE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==([0-9][A-Za-z0-9.+!_-]*)$")


def pins():
    out = {}
    for raw in (ROOT / "requirements.txt").read_text().splitlines():
        line = raw.strip()
        if line and not line.startswith("#"):
            m = REQ_LINE.match(line)
            assert m, f"requirements.txt line is not an exact '==' pin: {raw!r}"
            out[m.group(1)] = m.group(2)
    return out


def test_every_requirement_is_an_exact_pin():
    p = pins()
    assert len(p) >= 8
    assert not any(c in (ROOT / "requirements.txt").read_text() for c in (">=", "<=", "~=", "*", "@"))


def test_direct_dependencies_are_pinned():
    names = {n.lower() for n in pins()}
    assert {"numpy", "scipy", "pydantic", "fastapi", "uvicorn", "pytest", "hypothesis", "httpx"} <= names


def test_dockerfile_base_image_is_pinned_to_a_specific_tag():
    froms = re.findall(r"^FROM\s+(\S+)", (ROOT / "Dockerfile").read_text(), re.M)
    assert froms, "no FROM line"
    for image in froms:
        assert ":" in image and not image.endswith(":latest"), f"unpinned base image {image}"
        assert re.search(r":\d+\.\d+\.\d+", image), f"base image tag should carry a full version: {image}"


def test_dockerfile_installs_pinned_requirements_before_copying_the_source():
    text = (ROOT / "Dockerfile").read_text()
    assert text.index("COPY requirements.txt") < text.index("pip install -r requirements.txt") < text.index("COPY . .")


def test_makefile_has_the_required_targets():
    text = (ROOT / "Makefile").read_text()
    for target in ("run", "test", "bench", "check"):
        assert re.search(rf"^{target}:", text, re.M), f"Makefile is missing target {target!r}"


def test_dockerignore_keeps_junk_out_of_the_image():
    ignored = (ROOT / ".dockerignore").read_text().split()
    assert {"__pycache__/", ".pytest_cache/", ".hypothesis/", ".git/"} <= set(ignored)


@pytest.mark.skipif(os.environ.get("BONDENGINE_STRICT_ENV") != "1",
                    reason="only enforced in the container / `make local-check` (dev machines may differ)")
def test_installed_versions_match_pins():
    mismatched = {}
    for name, want in pins().items():
        have = metadata.version(name)
        if have != want:
            mismatched[name] = (have, want)
    assert not mismatched, f"installed != pinned: {mismatched}"
