import json
import pathlib
import random
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import pytest
from fastapi.testclient import TestClient

from bondengine.api import MAX_BATCH, NO_YIELD, TermSheet, app, price_many, price_one
from bondengine.models import Bond
from bondengine.pricing import price
from bondengine.risk import risk

client = TestClient(app)
SAMPLE = json.loads((pathlib.Path(__file__).parent.parent / "data" / "sample_termsheets.json").read_text())
FIELDS = ("ytm", "dirty", "accrued", "clean", "macaulay", "modified", "convexity", "dv01")

# 30/360: maturity on the 31st, settlement on the 30th -> time to the last flow is exactly 0
NO_YIELD_SHEET = dict(id="Z", coupon=0.05, frequency=2, issue="2024-03-31", maturity="2027-03-31",
                      day_count="30/360US", bdc="Unadjusted", settlement="2027-03-30")


def random_sheets(n, seed=3):
    rng, out = random.Random(seed), []
    for i in range(n):
        f = rng.choice([1, 2, 4, 12])
        issue = date(rng.randint(2015, 2024), rng.randint(1, 12), rng.randint(1, 28))
        mat = date(issue.year + rng.randint(1, 25), rng.randint(1, 12), rng.randint(1, 28))
        s = dict(id=f"R{i}", coupon=rng.choice([0.0, rng.uniform(0.005, 0.12)]), frequency=f,
                 issue=issue.isoformat(), maturity=mat.isoformat(),
                 day_count=rng.choice(["30/360US", "ACT/365F", "ACT/360", "ACT/ACT_ICMA"]),
                 bdc=rng.choice(["Unadjusted", "Following", "ModifiedFollowing", "Preceding"]),
                 stub=rng.choice(["short", "long"]),
                 settlement=(issue + timedelta(days=rng.randint(0, (mat - issue).days - 1))).isoformat())
        if rng.random() < 0.3:
            s["compounding"] = rng.choice([1, 2, 4, 12])
        y = rng.uniform(-0.01, 0.2)
        if rng.random() < 0.5:
            s["yield"] = y
        else:
            bond = TermSheet.model_validate({**s, "yield": y}).to_bond()
            m = s.get("compounding", f)
            s["clean_price"] = price(bond.cash_flows(), date.fromisoformat(s["settlement"]), y,
                                     bond.day_count, m).clean
        out.append(s)
    return out


# ------------------------------------------------------------------ happy paths
def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_sample_termsheets_match_cli_numbers():
    expect = {"B1": (99.020002, 5), "B2": (79.878474, 4), "B3": (100.290407, 5)}
    for s in SAMPLE:
        r = client.post("/price", json=s)
        assert r.status_code == 200
        b = r.json()
        assert b["ok"] and b["error"] is None and b["id"] == s["id"]
        assert b["clean"] == pytest.approx(expect[s["id"]][0], abs=1e-6)
        assert b["remaining_flows"] == expect[s["id"]][1]
        assert b["ytm"] == s["yield"]


def test_single_matches_scalar_engine_directly():
    s = SAMPLE[0]
    b = Bond.from_dict(s)
    fl, st = b.cash_flows(), date.fromisoformat(s["settlement"])
    pr, rk = price(fl, st, s["yield"], b.day_count, 2), risk(fl, st, s["yield"], b.day_count, 2)
    got = client.post("/price", json=s).json()
    assert got["clean"] == pr.clean and got["dirty"] == pr.dirty and got["accrued"] == pr.accrued
    assert (got["macaulay"], got["modified"], got["convexity"], got["dv01"]) == \
        (rk.macaulay, rk.modified, rk.convexity, rk.dv01)


def test_clean_price_round_trip_through_the_api():
    s = {k: v for k, v in SAMPLE[0].items() if k != "yield"}
    priced = client.post("/price", json=SAMPLE[0]).json()
    back = client.post("/price", json={**s, "clean_price": priced["clean"]}).json()
    assert back["ytm"] == pytest.approx(0.065, abs=1e-11)
    assert back["dv01"] == pytest.approx(priced["dv01"], rel=1e-9)


def test_compounding_override_and_holidays():
    base = {**SAMPLE[0]}
    a = client.post("/price", json=base).json()
    b = client.post("/price", json={**base, "compounding": 1}).json()
    assert a["dirty"] != b["dirty"]                          # annual vs semiannual compounding at the same yield
    c = client.post("/price", json={**base, "holidays": ["2027-01-15", "2026-07-15"]}).json()
    assert c["dirty"] == a["dirty"]                          # holidays move payment dates, not accrual time


def test_batch_matches_single_endpoint_item_by_item():
    sheets = random_sheets(200)
    batch = client.post("/price/batch", json={"bonds": sheets})
    assert batch.status_code == 200
    body = batch.json()
    assert body["count"] == 200 and body["failed"] == 0
    assert [r["id"] for r in body["results"]] == [s["id"] for s in sheets]      # order preserved
    for s, r in zip(sheets, body["results"]):
        single = client.post("/price", json=s).json()
        assert r["ok"] and r["remaining_flows"] == single["remaining_flows"]
        for f in FIELDS:
            assert r[f] == pytest.approx(single[f], rel=1e-9, abs=1e-10), (s["id"], f)


def test_batch_isolates_failures():
    good = {**SAMPLE[0], "id": "G1"}
    bad = {**NO_YIELD_SHEET, "clean_price": 99.0}
    priced_ok = {**NO_YIELD_SHEET, "id": "Y", "yield": 0.05}   # same bond *can* be priced at a yield
    body = client.post("/price/batch", json={"bonds": [good, bad, priced_ok, {**SAMPLE[1], "id": "G2"}]}).json()
    assert body["count"] == 4 and body["failed"] == 1
    r = body["results"]
    assert [x["ok"] for x in r] == [True, False, True, True]
    assert r[1]["error"] == NO_YIELD and r[1]["ytm"] is None and r[1]["dirty"] is None
    assert r[0]["clean"] == pytest.approx(99.020002, abs=1e-6) and r[3]["clean"] == pytest.approx(79.878474, abs=1e-6)
    # last flow (2.5 coupon + 100) is due at t = 0 in 30/360: nothing to discount, full coupon accrued
    assert (r[2]["dirty"], r[2]["accrued"], r[2]["clean"]) == (102.5, 2.5, 100.0)


def test_single_endpoint_reports_no_yield_as_422():
    r = client.post("/price", json={**NO_YIELD_SHEET, "clean_price": 99.0})
    assert r.status_code == 422 and "yield is undefined" in r.json()["detail"]


def test_price_many_is_thread_safe_and_deterministic():
    sheets = [TermSheet.model_validate(s) for s in random_sheets(60, seed=8)]
    ref = [r.model_dump() for r in price_many(sheets)]
    with ThreadPoolExecutor(8) as ex:
        runs = list(ex.map(lambda _: [r.model_dump() for r in price_many(sheets)], range(16)))
    assert all(run == ref for run in runs)


def test_price_one_and_price_many_agree_on_a_failing_sheet():
    ts = TermSheet.model_validate({**NO_YIELD_SHEET, "clean_price": 99.0})
    with pytest.raises(ValueError):
        price_one(ts)
    assert price_many([ts])[0].ok is False


def test_openapi_documents_the_endpoints():
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/health", "/price", "/price/batch"} <= set(paths)


# ------------------------------------------------------------------ validation (422, nothing priced)
def bad_cases():
    s = dict(SAMPLE[0])
    return {
        "both yield and clean": {**s, "clean_price": 99.0},
        "neither": {k: v for k, v in s.items() if k != "yield"},
        "unknown field": {**s, "colour": "red"},
        "bad frequency": {**s, "frequency": 3},
        "bad compounding": {**s, "compounding": 5},
        "bad day count": {**s, "day_count": "ACT/999"},
        "bad bdc": {**s, "bdc": "Sideways"},
        "bad stub": {**s, "stub": "medium"},
        "issue after maturity": {**s, "issue": "2030-01-01"},
        "settle on maturity": {**s, "settlement": s["maturity"]},
        "settle before issue": {**s, "settlement": "2023-01-01"},
        "yield below -m": {**s, "yield": -2.0},
        "negative coupon": {**s, "coupon": -0.01},
        "zero face": {**s, "face": 0},
        "non-positive clean": {**{k: v for k, v in s.items() if k != "yield"}, "clean_price": 0},
        "bad date": {**s, "settlement": "2026-13-45"},
        "string yield": {**s, "yield": "high"},
    }


@pytest.mark.parametrize("name", list(bad_cases()))
def test_invalid_term_sheets_rejected(name):
    sheet = bad_cases()[name]
    assert client.post("/price", json=sheet).status_code == 422
    assert client.post("/price/batch", json={"bonds": [SAMPLE[1], sheet]}).status_code == 422   # all-or-nothing


def test_batch_size_limits():
    assert client.post("/price/batch", json={"bonds": []}).status_code == 422
    assert client.post("/price/batch", json={}).status_code == 422
    too_many = [SAMPLE[1]] * (MAX_BATCH + 1)
    assert client.post("/price/batch", json={"bonds": too_many}).status_code == 422
    assert client.post("/price/batch", json={"bonds": [SAMPLE[1]] * 50}).json()["count"] == 50


def test_malformed_json_is_422_not_500():
    r = client.post("/price", content=b"{not json", headers={"content-type": "application/json"})
    assert r.status_code == 422
