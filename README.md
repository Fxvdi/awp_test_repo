# Handball Player Detection & Tracking

Computer-Vision-Pipeline zur automatischen Analyse von Handball-Spielvideos im Rahmen
des **Domänenprojekts I** (6. Semester, Data Science).

> **Hinweis:** Dies ist mein persönliches **Test- / Explorations-Repository**, abgeleitet
> aus dem größeren Gruppenprojekt-Repo. Es dokumentiert **meinen eigenen Beitrag** —
> Spielererkennung (Detection) und Verfolgung über die Zeit (Tracking) — nachvollziehbar
> anhand der Notebooks und Skripte. Kein produktionsreifer Code.

---

## Pipeline-Überblick

Mein Teil der Pipeline gliedert sich in zwei aufeinander aufbauende Stufen:

```
Video ──► 1. Detection ──► 2. Tracking ──► annotiertes Video + CSV
          (YOLO26)          (BoT-SORT)
```

### 1. Detection — Spielererkennung
- **Modell:** YOLO26 (Ultralytics), fine-getuned auf einem eigenen Datensatz
- **Datensatz:** 232 annotierte Bilder (Export via [Roboflow](https://roboflow.com),
  Workspace `kim-kaul`), 3 Klassen: `goalkeeper`, `player`, `referee`
- **Training:** [`scripts/train.ipynb`](scripts/train.ipynb) — 20 Epochen, `imgsz=640`,
  ausgehend von `yolo26x.pt`

### 2. Tracking — Verfolgung über Frames
- **Kernstück:** [`scripts/tracking_pipeline.py`](scripts/tracking_pipeline.py)
- **Tracker:** BoT-SORT (mit optionalem OSNet-ReID), ByteTrack als Baseline,
  mit handballspezifisch angepassten Konfigurationen (Kameraschwenk-Kompensation,
  Occlusion-Buffer, lockerere Matching-Schwellen für schnelle Richtungswechsel) —
  Varianten verglichen in [`evaluierungen.xlsx`](evaluierungen.xlsx)
- **Post-Processing:** Das zentrale Problem im Handball – **ID-Switches und Geister-Tracks**
  durch Verdeckungen im Gedränge – wird nachkorrigiert:
  `get_data → filter_ghosts → interpolate_tracks → detect_id_switches → merge_id_switches → render_video / tracking_summary`

---

## Projektstruktur

```
player-detection/
├── evaluierungen.xlsx              # Vergleich der Tracker-/Modellvarianten
├── scripts/
│   ├── train.ipynb                 # YOLO26-Training
│   ├── tracking_pipeline.ipynb     # Tracking-Pipeline (Notebook, Entwicklungsstand)
│   ├── tracking_pipeline.py        # produktive Tracking-Pipeline (Skript)
│   ├── botsort_custom.yaml         # BoT-SORT-Konfiguration, aktuell genutzt
│   ├── botsort_handball.yaml       # BoT-SORT mit ReID, Experiment (nicht aktiv genutzt)
│   ├── bytetrack_custom.yaml       # ByteTrack-Baseline
│   ├── team_classification.py      # Team-Classification (Teammitglied, siehe unten)
│   ├── team_classification_test.ipynb
│   └── data/                       # Tracking-Daten (CSV)
└── train/
    ├── data.yaml                   # YOLO-Datensatzkonfiguration
    └── README.roboflow.txt         # Datensatz-Info (Roboflow-Export)
```

> **Nicht im Repo enthalten** (per `.gitignore` ausgeschlossen, da > 100 MB bzw. binär):
> Modellgewichte (`*.pt`), Quell- und Ergebnisvideos (`*.mp4`, `*.avi`),
> Trainings-/Tracking-Ausgaben (`runs/`) sowie die Trainingsbilder.
> Diese lassen sich aus dem Training bzw. der Pipeline reproduzieren.

---

## Installation & Nutzung

```bash
pip install -r requirements.txt
```

**Tracking-Pipeline (CLI):**
```bash
python scripts/tracking_pipeline.py \
    --model scripts/player_detection3.pt \
    --source source/stug_test.mp4 \
    --output output_tracked.mp4 \
    --tracker botsort_custom.yaml \
    --csv tracking_data.csv
```

---

## Bekannte Limitierungen

- Die `train/data.yaml` nutzt **denselben Datensatz für Training und Validierung**
  (`val: ../train/images`); die Metriken sind daher optimistisch zu lesen.
- Das ReID-Modell `osnet_x0_25_market.pt` ist lokal nur als Platzhalter vorhanden
  (per `.gitignore` nicht Teil des Repos); ReID läuft standardmäßig deaktiviert.

---

## Sonstiges — nicht mein Beitrag

[`scripts/team_classification.py`](scripts/team_classification.py) und das zugehörige Test-Notebook
[`scripts/team_classification_test.ipynb`](scripts/team_classification_test.ipynb)
ordnen Spieler per Trikotfarben-Clustering (HDBSCAN auf einem 21-dimensionalen
LAB-/HSV-Feature) ihrem Team zu. **Dieser Teil stammt von einem Teammitglied** aus dem
größeren Gruppenprojekt und wurde von mir lediglich in mein Tracking-Setup eingebunden
und getestet — nicht selbst konzipiert oder implementiert. Die Rollenzuweisung
(Torwart/Schiedsrichter) ist dabei noch heuristisch und experimentell.
