import pathlib

from bondengine.cli import main
from bondengine.models import Bond

SAMPLE = str(pathlib.Path(__file__).parent.parent / "data" / "sample_termsheets.json")


def test_cli_runs_on_sample_data(capsys):
    assert main([SAMPLE]) == 0
    out = capsys.readouterr().out
    for bond_id in ("B1", "B2", "B3"):
        assert bond_id in out
    assert "clean" in out.lower()
    # implied yield recovered from the clean price must match the input yields
    assert "6.50000000%" in out and "7.00000000%" in out and "8.00000000%" in out


def test_cli_prints_risk_columns(capsys):
    assert main([SAMPLE]) == 0
    out = capsys.readouterr().out
    for col in ("Dmac", "Dmod", "convex", "DV01"):
        assert col in out
    b2 = next(line for line in out.splitlines() if line.startswith("B2"))
    assert "3.3205" in b2        # zero-coupon: Macaulay duration == remaining life in years


def test_cli_output_is_identical_across_runs(capsys):
    outs = []
    for _ in range(3):
        assert main([SAMPLE, "--schedule"]) == 0
        outs.append(capsys.readouterr().out)
    assert outs[0] == outs[1] == outs[2] and "pay 2029-01-15" in outs[0]


def test_cli_usage_error():
    assert main([]) == 2


def test_sample_bonds_build():
    import json
    for s in json.loads(open(SAMPLE).read()):
        assert Bond.from_dict(s).cash_flows()
