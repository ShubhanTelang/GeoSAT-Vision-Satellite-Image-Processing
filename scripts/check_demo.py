"""Offline smoke test using the original Flask app and bundled demo image."""
import io
import json
import os
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# Force the test to operate offline even when the user has a configured key.
os.environ["GEMINI_API_KEY"] = ""
os.environ["PORT"] = "5000"

from app import app  # noqa: E402

with app.test_client() as client:
    assert client.get("/").status_code == 200
    health = client.get("/api/health").get_json()
    assert health["ok"] and not health["gemini"]
    print("Home page and offline health endpoint: OK")
    with (ROOT / "sample_data/coastal_sample.png").open("rb") as sample:
        response = client.post("/api/analyze", data={"image": (sample, "coastal_sample.png")})
    assert response.status_code == 200, response.get_json()
    scene = response.get_json()
    print("Bundled demo analysis: OK")
    print("Working image:", scene["metadata"]["width"], "x", scene["metadata"]["height"])
    print("Class shares:", json.dumps(scene["percentages"], ensure_ascii=False))
    job = scene["job_id"]
    response = client.post("/api/mission/plan", json={
        "job_id": job, "mission": "water_buffer", "weights": [55, 30, 15], "count": 5,
    })
    assert response.status_code == 200, response.get_json()
    plan = response.get_json()
    print("Water-edge planner: OK")
    print("Eligible cells:", plan["eligible_count"])
    print("Shortlist:", [(x["id"], x["score"]) for x in plan["shortlist"]])
    result = client.get("/api/mission/export/" + job)
    assert result.status_code == 200
    with zipfile.ZipFile(io.BytesIO(result.data)) as archive:
        expected = {"README_FIRST.txt", "ranked_sites.csv", "action_plan.json", "priority_zone_map.png"}
        assert set(archive.namelist()) == expected
        assert archive.testzip() is None
    print("ZIP evidence export: OK")
    assert client.get("/api/report/" + job).status_code == 200
    print("Scene report: OK")
    archived = json.loads((ROOT / "docs/results/metrics.json").read_text(encoding="utf-8"))
    assert scene["percentages"] == archived["percentages"], "Archived class shares differ"
    assert plan["eligible_count"] == archived["plan"]["eligible_count"]
    assert [(x["id"], x["score"]) for x in plan["shortlist"]] == [
        (x["id"], x["score"]) for x in archived["plan"]["shortlist"]
    ], "Archived shortlist differs"
    print("Archived class shares and shortlist reproduced exactly.")
