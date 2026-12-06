import json
import pathlib

import bondengine


def test_package_imports():
    assert bondengine.__version__


def test_sample_data_is_valid_json():
    p = pathlib.Path(__file__).parent.parent / "data" / "sample_termsheets.json"
    assert len(json.loads(p.read_text())) >= 1
