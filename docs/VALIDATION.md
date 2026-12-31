# Validation

Offline verification of the packaged application, on Python 3.12 (Linux). Original runtime code was unchanged. The optional live Gemini API and optional GeoTIFF/Rasterio flow were not tested. The Windows import script was prepared for PowerShell; Windows execution was not available here.

## Runtime environment

```text
3.12.16
Flask 3.1.3
Werkzeug 3.1.9
numpy 2.3.5
opencv-python 5.1.0.95
Pillow 13.0.0
tifffile 2026.12.12
requests 2.34.2
python-dotenv 1.2.2
```

## Original unit tests

```text
test_analytics_profiles (test_mission_engine.MissionEngineTests.test_analytics_profiles) ... ok
test_distinct_sensitivity_and_zero_weights (test_mission_engine.MissionEngineTests.test_distinct_sensitivity_and_zero_weights) ... ok
test_export_and_preview (test_mission_engine.MissionEngineTests.test_export_and_preview) ... ok
test_grid_and_composition (test_mission_engine.MissionEngineTests.test_grid_and_composition) ... ok
test_mission_rankings (test_mission_engine.MissionEngineTests.test_mission_rankings) ... ok

----------------------------------------------------------------------
Ran 5 tests in 0.026s

OK
```

## Full demo workflow

```text
Home page and offline health endpoint: OK
Bundled demo analysis: OK
Working image: 540 x 462
Class shares: {"Bare land": 0.24, "Built-up": 2.21, "Shadow / Other": 10.11, "Snow / Cloud": 1.16, "Vegetation": 42.61, "Water": 43.67}
Water-edge planner: OK
Eligible cells: 23
Shortlist: [('R6C7', 92.1), ('R5C8', 88.7), ('R4C8', 82.8), ('R7C7', 78.1), ('R6C8', 77.7)]
ZIP evidence export: OK
Scene report: OK
Archived class shares and shortlist reproduced exactly.
```

These checks verify functionality and reproducibility, not scientific classification accuracy.
