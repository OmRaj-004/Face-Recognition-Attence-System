# Graph Report - Face Recognition Attence System  (2026-12-16)

## Corpus Check
- 11 files · ~16,309 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 5 file(s) not represented in the graph (top: (none) 3, .onnx 1, .xml 1)

## Summary
- 293 nodes · 590 edges · 11 communities (8 shown, 3 thin omitted)
- Extraction: 97% EXTRACTED · 3% INFERRED · 0% AMBIGUOUS · INFERRED: 15 edges (avg confidence: 0.89)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `f6c87d49`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- app.py
- test_system.py
- database.py
- VideoCamera
- attendance.py
- recognition.py
- FaceEngine
- Face Recognition Attendance System
- LBPHBackend
- scanner.js
- register.js

## God Nodes (most connected - your core abstractions)
1. `get_connection()` - 24 edges
2. `login_required()` - 20 edges
3. `_cursor()` - 20 edges
4. `FaceEngine` - 20 edges
5. `VideoCamera` - 18 edges
6. `main()` - 18 edges
7. `mark_attendance()` - 14 edges
8. `get_engine()` - 13 edges
9. `section()` - 13 edges
10. `LBPHBackend` - 12 edges

## Surprising Connections (you probably didn't know these)
- `Avoiding false positives` --references--> `PresenceTracker`  [INFERRED]
  README.md → attendance.py
- `Attendance is written by the backend` --references--> `mark_attendance()`  [INFERRED]
  README.md → attendance.py
- `Duplicate prevention` --references--> `mark_attendance()`  [INFERRED]
  README.md → attendance.py
- `Recognition` --references--> `LBPHBackend`  [INFERRED]
  README.md → recognition.py
- `Recognition` --references--> `DlibBackend`  [INFERRED]
  README.md → recognition.py

## Import Cycles
- None detected.

## Communities (11 total, 3 thin omitted)

### Community 0 - "app.py"
Cohesion: 0.08
Nodes (29): api_status(), bootstrap(), camera_start(), camera_stop(), delete_attendance(), delete_user(), export(), _export_csv() (+21 more)

### Community 1 - "test_system.py"
Cohesion: 0.13
Nodes (19): PresenceTracker, close_connection(), crop_face_region(), check(), main(), make_variants(), reset_state(), section() (+11 more)

### Community 2 - "database.py"
Cohesion: 0.13
Nodes (28): attendance_records(), dashboard(), toggle_user(), add_user(), attendance_by_user(), attendance_exists(), authenticate(), change_password() (+20 more)

### Community 4 - "attendance.py"
Cohesion: 0.09
Nodes (12): AttendanceResult, calculate_status(), mark_attendance(), _parse_hhmm(), within_attendance_window(), _boundary(), _put_label(), Attendance is written by the backend (+4 more)

### Community 5 - "recognition.py"
Cohesion: 0.09
Nodes (6): Recognition, build_detector(), DlibBackend, HaarDetector, RecognitionError, YuNetDetector

### Community 7 - "Face Recognition Attendance System"
Cohesion: 0.12
Nodes (16): 1. Install dependencies, 2. Verify the detector models exist, 3. Run, 4. Register people, API, Configuration, Face Recognition Attendance System, Features (+8 more)

### Community 9 - "scanner.js"
Cohesion: 0.39
Nodes (7): connect(), escapeHtml(), poll(), renderEvent(), scheduleReconnect(), setStatus(), setText()

### Community 10 - "register.js"
Cohesion: 0.50
Nodes (7): capture(), flash(), grabFrame(), startAuto(), stopAuto(), updateCount(), userId()

## Knowledge Gaps
- **3 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `VideoCamera` connect `VideoCamera` to `attendance.py`?**
  _High betweenness centrality (0.154) - this node is a cross-community bridge._
- **Should `app.py` be split into smaller, more focused modules?**
  _Cohesion score 0.08333333333333333 - nodes in this community are weakly interconnected._
- **Why does `FaceEngine` connect `FaceEngine` to `app.py`, `test_system.py`, `recognition.py`?**
  _High betweenness centrality (0.129) - this node is a cross-community bridge._
- **Should `test_system.py` be split into smaller, more focused modules?**
  _Cohesion score 0.12550607287449392 - nodes in this community are weakly interconnected._
- **Why does `How it works` connect `attendance.py` to `recognition.py`, `Face Recognition Attendance System`?**
  _High betweenness centrality (0.108) - this node is a cross-community bridge._
- **Should `database.py` be split into smaller, more focused modules?**
  _Cohesion score 0.12944523470839261 - nodes in this community are weakly interconnected._
- **Should `VideoCamera` be split into smaller, more focused modules?**
  _Cohesion score 0.07765151515151515 - nodes in this community are weakly interconnected._