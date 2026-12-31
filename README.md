# GeoSAT Vision 3.0 — GeoAction Edition

**Satellite Image Processing & Explainable Earth Observation Decision Support**

Digital Image Processing mini-project • Vidyalankar Institute of Technology, Mumbai

<p align="center">
  <img src="docs/results/ui_scene_dashboard.png" alt="GeoSAT Vision scene intelligence dashboard with image-processing outputs and land-cover analysis" width="780">
</p>

GeoSAT Vision is a local-first web application that transforms satellite-style raster imagery into interpretable land-cover maps, spatial evidence dashboards, ranked field-survey priorities and downloadable action-planning packs. It combines classical digital image processing, deterministic colour classification and transparent multi-criteria decision analysis (MCDA). Its optional Gemini integration provides language-based guidance; the image processing and ranking algorithms run locally, even without an API key.

> **Research and educational prototype.** The six land-cover groups are provisional display-RGB classifications. Rankings identify image-grid cells for further investigation, not verified geographic properties, risks, or development sites.

## Table of contents

- [Motivation and objectives](#motivation-and-objectives)
- [Features](#features)
- [System architecture and methodology](#system-architecture-and-methodology)
- [GeoAction: an explainable mission planner](#geoaction-an-explainable-mission-planner)
- [Demonstration data and results](#demonstration-data-and-results)
- [Installation and local execution](#installation-and-local-execution)
- [Usage](#usage)
- [Reproducibility and tests](#reproducibility-and-tests)
- [Repository structure](#repository-structure)
- [Academic documentation](#academic-documentation)
- [Limitations and future work](#limitations-and-future-work)
- [Project team and license](#project-team-and-license)

## Motivation and objectives

Satellite images provide rich visual information, but raw pixels alone do not immediately answer where an observer should investigate or what factors suggest a particular screening priority. GeoSAT Vision bridges classical image processing and a practical visual decision-support workflow.

- Enhance and inspect images using established digital image processing techniques.
- Separate visible land-cover patterns into understandable categories.
- Present spatial distribution rather than only aggregate percentages.
- Rank image-grid cells for user-selected conservation and urban-planning missions.
- Show the evidence behind each score, and produce a traceable report for subsequent verification.

## Features

| Component | Function |
|---|---|
| Scene intelligence | PNG/JPEG/TIFF upload, sample image, metadata and provisional land-cover map |
| Image processing | CLAHE enhancement, bilateral filtering, Canny boundaries, Otsu thresholding and morphology |
| Evidence dashboard | Class percentages, donut chart, eight-strip spatial profile, 8×8 interactive heatmap and per-cell composition |
| GeoAction planner | Four mission types, adjustable criteria weights, eligibility filters, ranked cells, visual map and inspection |
| Evidence pack | ZIP containing ranked sites CSV, action plan JSON, priority map PNG and interpretation notes |
| Scenario Lab | Illustrative land-cover changes for educational exploration |
| GeoAdvisor and field briefs | Optional Gemini-assisted natural-language explanation, with offline local fallback |
| GeoTIFF support | Optional Rasterio-based handling and metadata; no assumption of georeferenced priority coordinates |

<p align="center">
  <img src="docs/results/ui_evidence_dashboard.png" alt="Actual GeoSAT evidence dashboard showing the donut, spatial profile and interactive cell analysis" width="860">
</p>

## System architecture and methodology

```mermaid
flowchart TD
    A[Image upload or demo] --> B[Load raster and inspect metadata]
    B --> C[Working RGB image]
    C --> D[CLAHE and bilateral filter]
    D --> E[Canny, Otsu and morphological opening]
    C --> F[Deterministic RGB and HSV colour rules]
    F --> G[Six provisional land-cover classes]
    G --> H[Class composition and 8 by 8 spatial evidence]
    H --> I[Eligibility and weighted mission scoring]
    I --> J[Ranked cells and priority map]
    J --> K[CSV, JSON and PNG evidence pack]
    H --> L[Scenario Lab and GeoAdvisor]
    J --> M[Optional field brief]
    L -. optional .-> N[Gemini language synthesis]
    M -. optional .-> N
```

The active v3 pipeline is implemented in `app.py`, `processor.py` and `mission_engine.py`.

| Stage | Method and role |
|---|---|
| Acquisition | Decode image, record metadata, adapt to working RGB representation |
| Enhancement | CLAHE on the LAB lightness channel (clip limit 1.7; tile grid 8×8) |
| Smoothing | Bilateral filter (diameter 5; colour and spatial sigma 33) |
| Edge detection | Canny edge preview (thresholds 75 and 150) |
| Thresholding | Otsu global grayscale threshold |
| Morphology | 3×3 opening to clean the binary mask |
| Classification | Deterministic colour rules applied to working RGB, independently of the enhanced display |
| Spatial analysis | Per-class pixel fractions, eight spatial profiles, 64 raster cells and pixel-distance indicators |
| Decision support | Eligibility constraints and normalised weighted mission score |

The active v3 analysis uses the enhancement and segmentation stages as visual diagnostics. Older educational algorithms remain available in the archived `app_legacy.py` and `processor.py`; they are not all part of the v3 analysis route.

### Visual processing evidence

| Input | Contrast enhancement | Edge-preserving smoothing |
|:---:|:---:|:---:|
| <img src="docs/results/original.png" alt="Original demo image" width="250"> | <img src="docs/results/enhanced.png" alt="CLAHE-enhanced image" width="250"> | <img src="docs/results/denoised.png" alt="Bilateral-filtered image" width="250"> |

| Canny edges | Otsu mask | Morphological opening |
|:---:|:---:|:---:|
| <img src="docs/results/edges.png" alt="Canny edge display" width="250"> | <img src="docs/results/otsu.png" alt="Otsu mask" width="250"> | <img src="docs/results/morphology.png" alt="Cleaned binary mask" width="250"> |

| Provisional class map | Land-cover overlay |
|:---:|:---:|
| <img src="docs/results/class_map.png" alt="Six-class land-cover map" width="390"> | <img src="docs/results/overlay.png" alt="Colour classification over original image" width="390"> |

## GeoAction: an explainable mission planner

GeoAction divides the working image into an 8×8 grid (64 cells) and computes the local cover composition and relative spatial evidence in each cell. It first excludes cells that fail a mission's eligibility conditions, then ranks the remaining cells.

| Mission | Screening intent |
|---|---|
| Water-edge protection | Vegetated areas near mapped water |
| Urban cooling | Built-looking regions with sparse vegetation |
| Bare-land restoration | Bare-looking areas for closer assessment |
| Habitat monitoring | Vegetation-focused field checks |

For eligible cells, the mission engine applies:

```text
Score = 100 × (w1 × Opportunity + w2 × Spatial relevance + w3 × Evidence clarity)
w1 + w2 + w3 = 1
```

The default weight input is 55/30/15. The algorithm normalises nonnegative weights; components are proxies derived from image composition and spatial indicators. The result is a relative screening score, not a probability or certified assessment. Coordinates such as R6C7 designate image rows and columns only.

<p align="center">
  <img src="docs/results/mission.png" alt="Water-edge protection priority map with ranked grid cells" width="700">
</p>

The user can open individual grid cells, compare each score's components, adjust weights, review suggested verification tasks, and export the screening evidence.

## Demonstration data and results

The bundled `sample_data/coastal_sample.png` is a **540 × 462 RGB PNG**, containing **249,480 pixels**, used by the academic submission. It has no verified georeference. The sample's geographic source, sensor and acquisition date are not established in the recovered files. No external training dataset, labelled ground truth or trained classification model is supplied; classification is rule-based.

The archived records below were computed from this sample using the finalized application. The class shares and priority shortlist have also been reproduced in the current packaging validation.

### Land-cover composition

| Provisional class | Share of working image |
|---|---:|
| Water | 43.67% |
| Vegetation | 42.61% |
| Built-up | 2.21% |
| Bare land | 0.24% |
| Snow / Cloud | 1.16% |
| Shadow / Other | 10.11% |

<p align="center">
  <img src="docs/results/distribution_chart.png" alt="Chart of the six demo-image land-cover shares" width="650">
</p>

### Image processing diagnostics

| Diagnostic | Archived value |
|---|---:|
| Grayscale standard deviation before CLAHE | 30.91 |
| Grayscale standard deviation after CLAHE | 40.63 |
| Canny edge pixel share | 4.98% |
| Pixels changed by morphological opening of the Otsu mask | 0.639% |

These are image-level diagnostics, not measures of land-cover classification accuracy.

### Water-edge protection case study

Default weights: 55/30/15. Requested sites: 5. Eligible cells: 23 out of 64.

| Rank | Grid cell | Relative screening score / 100 |
|---:|---|---:|
| 1 | R6C7 | 92.1 |
| 2 | R5C8 | 88.7 |
| 3 | R4C8 | 82.8 |
| 4 | R7C7 | 78.1 |
| 5 | R6C8 | 77.7 |

[Archived metrics JSON](docs/results/metrics.json) · [Ranked sites CSV](docs/results/ranked_sites.csv) · [Spatial profile](docs/results/spatial_profile.png) · [Vegetation heatmap](docs/results/vegetation_heatmap.png) · [Histograms](docs/results/histograms.png)

### Additional user-image worked example

The two previously created user-image illustrations are included separately, as they use a different input from the 540×462 demo. They are not the source of the metrics above.

<p align="center">
  <img src="docs/examples/GeoSAT_User_Image_8x8_Grid_Explained.png" alt="Worked example of row and column addresses on a separate 8 by 8 image grid" width="680">
</p>

[View full-resolution processing-stage illustration](docs/examples/GeoSAT_User_Image_Actual_Processing_Stages.png).

## Installation and local execution

**Requirements:** Python 3 (3.12 used for packaging verification), pip, and optionally VS Code. No paid API key is necessary for core processing.

### Windows (VS Code PowerShell)

```powershell
git clone https://github.com/ShubhanTelang/GeoSAT-Vision-Satellite-Image-Processing.git
cd GeoSAT-Vision-Satellite-Image-Processing
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

If already working inside a clone, start at the virtual-environment step. Using the virtual-environment executable directly avoids PowerShell activation issues. If `py` is unavailable, use `python -m venv .venv`. The bundled `run_windows.bat` is another option.

Open **http://127.0.0.1:5000**. Stop the server using Ctrl+C.

### macOS / Linux

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python app.py
```

For optional GeoTIFF dependencies, install `requirements-geotiff.txt` instead of the base requirements. Rasterio installation depends on your operating system and Python version.

### Optional Gemini configuration

Copy the safe template locally:

```powershell
Copy-Item .env.example .env
code .env
```

Set your own `GEMINI_API_KEY`, optionally adjust `GEMINI_MODEL`, and restart the server. The default configured model name is `gemini-2.5-flash`; model availability, quota and charges depend on the provider. `GEMINI_GROUNDING=1` optionally enables search grounding when supported. The UI's Verify Gemini connection action tests the configured remote service. Do not commit `.env`; the GitHub package contains only `.env.example`.

GeoAdvisor can send scene summaries, mission evidence, metadata, questions and conversation context to the configured service, not original image bytes. Use non-sensitive data, and check the service's privacy terms and settings before enabling online mode. The local fallback works without a key.

## Usage

1. Click **Use demo image** or upload an image (PNG, JPEG, TIFF).
2. Inspect the processing stages and land-cover chart.
3. Explore the spatial profile and 8×8 heatmap; choose a cell.
4. Select a GeoAction mission, configure weights, and click **Find priority zones**.
5. Inspect the ranked cell scores and next-step suggestions.
6. Export the evidence pack ZIP for later analysis or review.
7. Optionally explore Scenario Lab and GeoAdvisor. Scenarios are illustrations rather than predictions.

The site is a browser-based application served by Flask. Its default bind address is local-only; it is not a GitHub Pages static site or a production deployment.

### Technology stack

| Layer | Technology |
|---|---|
| Server | Python, Flask, Werkzeug |
| Image processing and arrays | OpenCV, NumPy, Pillow, tifffile |
| Optional raster metadata | Rasterio |
| Browser | HTML, CSS, vanilla JavaScript |
| Decision support | Custom deterministic MCDA engine |
| Optional AI explanation | Gemini REST integration, requests, python-dotenv |
| Testing | Python unittest and offline Flask test client |

## Reproducibility and tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts/check_demo.py
```

The original five tests exercise grid coverage, mission ranking, weight handling, visual/CSV export and spatial profiles. The added smoke test loads the bundled demo through Flask, checks the health endpoint, runs the default mission, verifies the ZIP and report, and compares class shares and the shortlist to the archived results. It explicitly disables the live Gemini API.

[Validation evidence and environment](docs/VALIDATION.md) · [Image and academic provenance](docs/PROVENANCE.md)

## Repository structure

```text
GeoSAT-Vision-Satellite-Image-Processing/
├── app.py                         # Active Flask server
├── app_legacy.py                  # Earlier educational implementation
├── processor.py                   # Raster and DIP algorithms
├── mission_engine.py              # Spatial analysis and mission scoring
├── templates/
│   └── index.html                 # Web interface
├── static/                        # CSS, JS, logo, and demo asset
├── sample_data/
│   └── coastal_sample.png
├── runtime/
│   └── .gitkeep
├── tests/
│   └── test_mission_engine.py
├── scripts/
│   └── check_demo.py
├── docs/
│   ├── academic/                  # Poster and presentation source/PDF
│   ├── results/                   # Original images, dashboards, CSV, JSON
│   ├── examples/                  # Separate user-image worked example
│   ├── PROVENANCE.md
│   └── VALIDATION.md
├── .env.example
├── .gitignore
├── LICENSE
├── requirements.txt
├── requirements-geotiff.txt
├── run_windows.bat
├── START_HERE.txt
└── README.md
```

## Academic documentation

The original DIP mini-project materials are preserved.

- [A3 poster — print PDF](docs/academic/GeoSAT_Vision_A3_Poster_PRINT.pdf)
- [A3 poster — editable PowerPoint](docs/academic/GeoSAT_Vision_A3_Poster_EDITABLE.pptx)
- [15-slide presentation — PDF preview](docs/academic/GeoSAT_Vision_DIP_Mini_Project_Presentation_PREVIEW.pdf)
- [Editable presentation](docs/academic/GeoSAT_Vision_DIP_Mini_Project_Presentation.pptx)

The original presentation includes editable contribution placeholders on slide 14. Replace them with actual contributions before formal submission or public distribution; individual technical duties have not been inferred.

## Limitations and future work

- Display colour, shadows, clouds, mixed pixels and seasonal changes can cause misclassification. No ground-truth accuracy, confusion matrix, trained ML model or calibrated NDVI is claimed.
- Pixel distance and grid-cell area are not physical distance or ground area. Georeferenced data, sensor band identification and appropriate calibration are required for physical quantities.
- Scores depend on source imagery, working resolution, grid placement and selected weights. They are not legal, ecological or engineering feasibility decisions.
- GeoAction suggestions require independent geographic and field validation.
- The server stores active image sessions in memory. No persistent database, authentication or multi-user production hardening is included.
- Gemini is optional and its generated explanations must be checked.

Possible next steps: integrate labelled reference datasets, validate classification performance, support explicit multispectral band selection and calibrated indices, add coordinate-aware spatial analysis, and evaluate missions against verified field observations.

## Project team and license

**Department of Electronics and Computer Science (EXCS A)**  
Vidyalankar Institute of Technology, Mumbai

| Team member | Roll number |
|---|---|
| Shubhan S. Telang | 23108A0003 |
| Arnav Kadam | 23108A0012 |
| Parth Boke | 23108A0029 |

**Faculty guide:** Prof. Rajashree Soman

The existing repository's MIT [LICENSE](LICENSE) is preserved. Third-party imagery and other materials may have separate rights; verify image provenance, collaborator permission and academic publication permissions before making this repository public.
