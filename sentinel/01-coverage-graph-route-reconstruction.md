# Project Document 1 — Coverage-Graph Route Reconstruction (CGRR)

**Programme:** Gujarat Police CCTV Integration & AI Hackathon (Sentinel) — national-level challenge to unify 80,000+ CCTV cameras across Gujarat into one analytics platform.
**Organiser / partners:** Gujarat Police (Home Department) with i-Hub Gujarat as organising partner; NFSU and Dhirubhai Ambani University as knowledge partners.
**Category fit:** Category 1 (students, researchers, academics, DPIIT-recognised startups) or Category 2 (companies, system integrators, LLPs) — the architecture is identical; only the entity documents differ.
**Document type:** Solution presentation + technical proposal / high-level design, in one file.
**Version:** 1.0.

> **timeline note (verify before submitting).** As of 27 Sept 2026 the published schedule for this edition has already run: submissions closed 15 Sept 2026, shortlisting was announced the same evening, the Grand Finale ran 22–23 Sept at i-Hub Gujarat, and results/prizes were scheduled for 23 Sept 2026. Treat this document as a submission-ready spec for the next round / next edition / an adjacent public-safety challenge, and re-confirm every number below against the Sentinel portal, because prize splits and model lists have been reported inconsistently in the press (₹37 lakh was quoted in some coverage, ₹51 lakh in the portal-derived breakdown).
>
> **Confirmed programme facts used throughout.** Mandatory model: Model 1, Centralised CCTV Registry & GIS Foundation, which must be combined with one or more further models (hybrid/custom architecture explicitly allowed). Sandbox: a proving ground of 30+ geographically spread cameras served as simulated live feeds over RTSP / WebRTC / HLS, none of which can be downloaded. Hackathon-day test: teams receive a **vehicle number** and must track that vehicle across camera locations, producing its **full route with a timestamped, location-wise movement history**. Feeds to be correlated with VAHAN, SARTHI, eGujCop, AFIS and NAFIS. Judging covers seven areas (Section 11) and explicitly rewards working software — mock-ups and concept videos are rejected.

---

## 1. Executive summary

### 1.1 One-paragraph pitch

80,000 cameras are not a video wall; they are a **sparse, noisy sensor network** spread over 200,000 km² of road. Any system that treats them as a wall — streams to the centre, one model per frame, one box per detection — dies on bandwidth, on night-time image quality, and on the fact that ANPR simply *misses most passes*. CGRR treats the mandatory registry as the product: every camera becomes a node in a **GIS coverage graph** carrying its field-of-view footprint, its capability vector, its health state and its estimated clock offset. A vehicle query is then answered the way a human investigator reasons — as an inference problem over a graph, not a lookup over detections. Every hop of the reconstructed route is badged **observed** or **inferred**, gaps are surfaced as explicit corridors with a ranked *"cameras to check next"* worklist, and the whole timeline is exported with a tamper-evident hash chain and an audit entry. The result is not just a route: it is a route an officer can defend in court.

### 1.2 At a glance

| Item | Value |
|---|---|
| Idea name | **Coverage-Graph Route Reconstruction (CGRR)** |
| Tagline | *Track the vehicle — and tell the officer exactly where to look next.* |
| Core thesis | At 80,000 heterogeneous cameras, the bottleneck is not detection accuracy. It is **knowing which cameras could plausibly have seen the target, and how much each observation can be trusted.** |
| Mandatory model covered | Model 1 (Centralised CCTV Registry & GIS Foundation) — as a queryable coverage graph, not an asset spreadsheet |
| Additional models | Federation across departments (custody stays local), hybrid edge/cloud analytics, cross-camera tracking, automated alerting |
| Explicit bonus items hit | Hybrid architecture, cross-camera tracking, edge processing, automated alerts |
| Primary day-test answer | Full route with per-hop `observed`/`inferred` badges, travel-time intervals, and gap windows |
| Differentiator no other team will ship | Inference surfacing: *"between 14:12 and 14:40 we have no read; only corridors A and B are plausible; check cameras 412, 419, 430 first."* |
| Deployment reality | Edge-first: raw video stays where it is; the centre receives events, embeddings and hashes; clips are pulled on demand, second-by-second (§5.8, §9) |
| Evidence posture | Cross-camera clock alignment + hash-chained segments + court-ready evidence pack with chain of custody |
| Governance posture | Case-ID-scoped access, retention-policy engine per department, mandatory audit of every unmask |
| Deliberately out of scope | Unsupervised live face matching, covert re-identification of persons without a case authorisation |

### 1.3 Why this wins the scoring table

Six of the seven judged areas are about **engineering**, not model accuracy: architecture and HLD quality, platform maturity, scalability and PoC readiness for ~80,000 cameras, completeness of submission, and the presentation itself. CGRR is designed backwards from those criteria. It answers the day test *and* shows the jury the two things they never get from hackathon teams: a bandwidth arithmetic that is actually deployable, and an honest, visible representation of uncertainty — which is the only kind of analytics a police force can take to court.

---

## 2. Problem statement, as the programme defines it

Gujarat Police operates CCTV through **26 separate government departments** — Police, Health, GSRTC, Panchayat, Municipal bodies and others — each with its own vendor, storage, retention period and access rules. Cameras range from modern IP units to legacy analogue through DVRs, from 8 MP highway domes to grainy 1 MP Panchayat installations with weak night performance.

The programme's stated goal is to **integrate these silos into one video management and analytics platform** that can:

1. integrate heterogeneous CCTV systems into a single operational picture;
2. correlate live feeds with government databases (VAHAN for vehicle registration, SARTHI for driving licences, eGujCop/CCTNS for case records, AFIS/NAFIS for fingerprints and biometrics);
3. apply AI to detect and identify persons, vehicles and events of interest;
4. generate **real-time alerts** for faster, better-informed police response;
5. remain secure and scalable to the full 80,000+ camera estate.

The sandbox provides a live simulation of that estate (30+ cameras, roughly 50 geographically spread feeds, ~12 hours) served as RTSP, WebRTC and HLS endpoints that cannot be downloaded — so any solution must be **live-stream-native**, robust to reconnects, and unable to cheat by pre-processing a video file.

The hackathon-day evaluation is brutally specific: *given a vehicle number, produce the vehicle's full route with a timestamped, location-wise movement history across camera locations.*

---

## 3. Core insight: why the obvious solution fails

Every team will build the same thing: a detector, a plate OCR, a ReID embedding, a dashboard, and a promise that it scales. Here is what actually breaks.

### 3.1 ANPR is sparse, and everyone pretends it is not

A vehicle crossing an intersection is captured for a fraction of a second, at an angle, at night, often with motion blur, headlight glare, a dirty plate or a non-standard font. Real-world read rates for non-forensic installations sit far below the 95% that demos imply. A five-camera route for one trip therefore arrives with **holes**, and a naive pipeline that only plots "detections on a map" shows a broken line — which the jury reads as *our system lost the vehicle*.

### 3.2 Heterogeneity destroys naive fusion

26 departments means 26 sets of clock behaviour, resolution, frame rate, codec, retention and mounting geometry. Two cameras that both "saw" the vehicle can disagree about the time by seconds to minutes. A timeline assembled by concatenating detections is therefore not merely incomplete — it can be **wrong**, and wrong timestamps are worse than missing ones in an investigation.

### 3.3 Centralising 80,000 streams is physically impossible

Take a conservative H.265 1080p main stream at 2 Mbps and assume only that:

```
80,000 cameras × 2 Mbps = 160 Gbps sustained
                        ≈ 20 GB/s
                        ≈ 1.7 PB/day of continuous ingest
```

(All figures estimated; real per-camera bitrates vary from 0.5 Mbps to 8 Mbps, and multi-stream/multi-codec recording pushes the total up, not down.) No procurement in this programme will fund 160 Gbps of WAN and 1.7 PB/day of central storage, so the "central VMS that swallows every feed" architecture is dead on arrival — and every team that pitches it will be asked exactly this question by the technical jury.

### 3.4 Nobody can answer the question that decides court cases

*"Was the camera at that location working at the time in question — and is this timeline untouched?"* Today, nobody can answer that with confidence across 26 departments. Evidence gets challenged, and investigations slow down while someone physically travels to a site to pull a DVR.

### 3.5 The insight in one line

> Because passes are sparse, the useful product is not a detector — it is a **reasoner over a coverage graph**, whose output is a route annotated with confidence and a worklist of what to check by hand.

---

## 4. Solution overview

### 4.1 Layered architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│ L6  Consumer surfaces                                                       │
│     Investigator console · Route explorer · Alert inbox · Evidence pack     │
│     Public-safety dashboards · Read-only audit export for oversight         │
├─────────────────────────────────────────────────────────────────────────────┤
│ L5  Intelligence services                                                   │
│     Route reconstruction (HMM/Viterbi over coverage graph) · Gap analyser   │
│     Next-best-camera ranker · Watchlist matcher · Anomaly/pattern engine    │
├─────────────────────────────────────────────────────────────────────────────┤
│ L4  Observation store (event ledger)                                        │
│     ANPR reads · vehicle attributes · ReID embeddings · hashes · provenance │
│     Append-only · hash-chained per segment · case-scoped indices            │
├─────────────────────────────────────────────────────────────────────────────┤
│ L3  Coverage graph & registry  ── MODEL 1 ──                                │
│     Camera node · GIS FOV footprint · capability vector · health state      │
│     GPS/clock offset estimate · road-network reachability edges             │
├─────────────────────────────────────────────────────────────────────────────┤
│ L2  Federated access layer                                                  │
│     Adapter mesh over each department's existing VMS/DVR (ONVIF, GB28181,   │
│     RTSP, vendor SDKs). Custody and retention stay with the owner. The      │
│     centre gets metadata; clips are pulled on demand with an audit record.  │
├─────────────────────────────────────────────────────────────────────────────┤
│ L1  Edge analytics nodes (per gateway / per handful of cameras)             │
│     Detection · plate OCR · vehicle attributes · quality scoring            │
│     Store-and-forward buffer for offline sites · clock anchoring            │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 4.2 Query flow for the day test (vehicle number in → route out)

```
vehicle number
      │
      ├─(1)─► normalise + VAHAN/SARTHI enrichment
      │        make · model · colour · class (2W/4W/LCV) · state of issue
      │        → drives expected plate format, expected appearance, road speed prior
      │
      ├─(2)─► exact-match read retrieval (plate → observations, time-ordered)
      │        + fuzzy retrieval (edit distance ≤ 1–2) for OCR-confusable reads
      │
      ├─(3)─► coverage-graph candidate expansion
      │        from each observed read, expand to all cameras whose FOV polygon
      │        intersects a plausible corridor reachable within the observed
      │        travel-time budget (map-matched distances, class-specific speeds)
      │
      ├─(4)─► posterior path inference (Viterbi over the candidate subgraph)
      │        emission = P(read | class, plate format, camera capability, quality)
      │        transition = P(travel time | map-matched distance, time of day)
      │
      ├─(5)─► annotate every hop
      │        observed  (a read exists, with OCR confidence + calibrated score)
      │        inferred  (no read; posterior mass on this corridor, with interval)
      │
      ├─(6)─► gap analysis
      │        time windows with no read → ranked corridors + ranked cameras
      │        "check next" = posterior(corridor) × detectability(camera) ÷ review cost
      │
      └─(7)─► render route timeline + auto-composed evidence pack
               hash chain verified · clock offsets disclosed · audit entry written
```

### 4.3 What the officer sees

| Timeline element | Rendering | Underlying data |
|---|---|---|
| Confirmed sighting | Solid pin, plate thumbnail, OCR confidence | Observation with `source=anpr` |
| Attribute-only sighting | Dashed pin, "vehicle class matched, plate unread" | Observation with `source=attribute` |
| Inferred transit | Faded corridor line with time interval | Viterbi posterior over graph |
| Gap window | Amber band: *"no observation 14:12–14:40"* | Empty observation interval + candidate corridors |
| Next best cameras | Ranked list with distance and reason | Coverage graph + detectability model |
| Evidence pack | One-click export with hashes and audit trail | Ledger + time service |

---

## 5. Component specification

### 5.1 Registry & GIS coverage graph (mandatory Model 1)

The registry answers, for any camera in the estate: *who owns it, where it is, what it can see, what it can read, and is it alive right now?*

**Camera node fields**

| Field | Type | Notes |
|---|---|---|
| `camera_id` | UUID | Stable internal identity |
| `owner_dept` | enum | Police / Health / GSRTC / Panchayat / Municipal / … (26 values) |
| `external_ref` | string | Vendor NVR channel, department asset code |
| `location` | GeoPoint | WGS-84; survey-grade where available, else geocoded with a confidence field |
| `mount` | {height_m, azimuth_deg, tilt_deg, roll_deg} | From commissioning sheet or calibration workflow |
| `optics` | {fov_h_deg, fov_v_deg, focal_px, sensor_mp, ir} | Drives the FOV footprint |
| `fov_polygon` | Polygon | Ground-plane projection, clipped to intervisibility (§5.1.1) |
| `capability_vector` | {plate_readable, plate_px_at[y], vehicle_class, colour, make_model, person_attr, reid} | Per-attribute capability, not a single "AI-enabled" flag |
| `stream_endpoints` | [{proto: rtsp\|webrtc\|hls, url, sub_streams}] | Main + sub-stream |
| `retention_days` | int | Owner's policy; feeds the retention engine |
| `record_mode` | enum | Continuous / motion / schedule — determines evidentiary completeness |
| `health` | {state, last_frame_ts, fps, bitrate, blur_score, exposure_score} | Heartbeat-derived |
| `clock_offset_ms` | int ± CI | Estimated, never assumed (§5.6) |
| `purpose_policy` | {allowed_case_types, requires_authorisation} | Governance |

**5.1.1 Field-of-view footprint.** Project the camera frustum onto the ground plane using mount geometry and optics, then clip it against line-of-sight obstructions where a DEM or building footprint layer is available. The output polygon is what makes "which cameras could have seen this vehicle" a geometric query rather than a guess.

**5.1.2 Plate readability criterion (the field nobody else will include).** A plate is only readable when it is wide enough in pixels for OCR to work reliably. With a pinhole model:

```
plate_px ≈ focal_px × plate_width_m ÷ distance_m
usable  ⟺ plate_px ≥ ~130 px
```

For an Indian plate ≈ 0.52 m wide and a 1080p camera with ~1000 px focal length, the readable envelope is roughly **4 m to 12 m** of depth. That single number explains most "the camera exists but read nothing" gaps — and it is why CGRR stores `plate_px_at[]` per camera rather than a boolean. In the presentation, this one slide does more for credibility than any accuracy claim.

**5.1.3 Coverage truth.** Using the road network and the FOV polygons, compute, per road segment and per time band: *how many cameras with plate-readable envelopes cover it, from which directions?* This produces the **realised coverage map** — the map that decides where the next 500 cameras go (an optional add-on module, see §17.3).

**5.1.4 Reachability edges.** Precompute, for every camera pair, the map-matched road distance and class-specific travel-time distribution (OSRM/Valhalla over the state road graph, with time-of-day speeds). These edges turn 80,000 nodes into a sparse, queryable graph — the substrate for Viterbi in §5.5. Only pairs within a plausible travel-time threshold get an edge, which is what keeps inference tractable at scale.

### 5.2 Federated access layer (the connector mesh)

**Design rule: nothing migrates.** Each department keeps its own VMS, storage and retention. We add:

1. an **adapter** per vendor family (ONVIF/Profile S+T, GB28181, RTSP direct, Hikvision/Dahua/CP Plus/Matrix SDKs, plus a generic DVR puller where only a proprietary client exists);
2. a **registry agent** that reports camera inventory and heartbeat upstream;
3. an **edge node** (Section 5.3) that consumes streams locally and emits events;
4. an **on-demand clip broker** — the only component allowed to pull raw video, and only for a case-scoped request, with an audit record written before the first byte is transferred.

This is what makes the "80,000 cameras" slide credible: the centre's steady-state ingest is **events, not pixels**.

### 5.3 Edge analytics node

| Aspect | Decision | Rationale |
|---|---|---|
| Host | Shared gateway appliance per site (CPU + optional entry GPU/NPU) | Amortise over 4–16 cameras; no per-camera hardware cost |
| Detector | Small YOLO-class vehicle detector, quantised | Vehicle-centric first; person analytics capability-gated per camera |
| Plate | Detector + perspective rectification + CRNN OCR + Indian-format validator | Rectification before OCR is what buys night-time accuracy |
| Attribute | Class, colour, make/model classifier on crops | Enables attribute-only sightings when the plate fails |
| ReID | Compact vehicle embedding | Supports appearance continuity across non-ANPR cameras |
| Quality gate | Blur, exposure, plate_px, glare scores attached to every event | Lets the centre *weight* observations instead of trusting them blindly |
| Buffer | Local ring buffer with store-and-forward | Panchayat links drop; a recovered link must backfill, not lose evidence |
| Sub-stream strategy | Analytics on sub-stream, high-res main stream only for plate crops | Bandwidth and CPU discipline |
| Emitted payload | ~1–5 KB per event (no frames except the crop) | Keeps central ingest in the hundreds of Mbps, not hundreds of Gbps |

**Emitted event (abridged):**

```json
{
  "event_id": "01J...",
  "camera_id": "b1f2...",
  "ts_device": "2026-09-22T14:12:07.412+05:30",
  "ts_anchor": "2026-09-22T14:12:07.290+05:30",
  "clock_offset_ms": -122,
  "plate": {"raw": "GJ01AB1234", "text": "GJ01AB1234", "ocr_conf": 0.93,
            "valid_format": true, "state": "GJ"},
  "vehicle": {"class": "car", "colour": "white", "make_model": "hatchback"},
  "quality": {"blur": 0.11, "plate_px": 168, "glare": 0.04, "night": false},
  "direction_deg": 41,
  "speed_est_kph": 34,
  "reid_emb": "…b64…",
  "crop_ref": "edge://site-114/2026-09-22/14/crop-8812.jpg",
  "chain": {"prev_hash": "…", "hash": "…"}
}
```

### 5.4 Observation store

Append-only event ledger, partitioned by `(day, dept, region)`.

* **Plate index** — normalised plate → observations, with fuzzy variants (edit distance ≤ 2) indexed separately so a single OCR slip does not lose a sighting.
* **Attribute index** — class/colour/make for searches where the plate was never read.
* **Vector index** — ReID embeddings for appearance continuity and cross-camera association.
* **No frames by default.** Crops live at the edge; the ledger stores references plus hashes.
* **Hash chaining** — each event contains `prev_hash`/`hash`, so a per-camera per-day segment can be verified later (§5.6). Tampering is detectable, not just forbidden.

### 5.5 Route reconstruction engine

This is the intellectual core, and it is deliberately borrowed from a solved problem: **HMM map-matching** (Newson & Krumm) — except the hidden states are *cameras*, not road links.

**States.** Cameras in the candidate subgraph. Candidate subgraph = cameras whose FOV polygon intersects a corridor reachable from an observed read within a plausible time budget, expanded hop-by-hop.

**Emission probability** — how likely is this camera to produce this (or no) read?

```
log e(m) = log P(read | plate_class, capability_vector, plate_px, night, glare)
```
Calibrated on the sandbox feeds by injecting known plates and measuring the read rate as a function of quality covariates. Missing reads are modelled explicitly — an unreadable camera is *expected* to be silent, and silence therefore carries information.

**Transition probability** — how likely is this hop?

```
log a(i→j) = log P_travel( Δt | distance(i,j), class, hour_of_day )
             + log P_route_plausibility( i → j | road network, direction constraints )
```
`P_travel` is a log-normal fitted from observed same-plate pairs across the estate (which the system accumulates as a by-product of normal operation).

**Decoding.** Viterbi for the MAP path; forward-backward for per-hop posterior margin, which becomes the displayed confidence on each `inferred` hop. Ties and split posterior mass across corridors are exactly the gap windows surfaced to the officer.

**Gap report and next-best-camera ranking.**

```
score(camera c, gap window W) = P(corridor contains vehicle in W)      ← posterior
                              × detectability(c, vehicle class, hour)   ← capability + plate_px
                              ÷ review_cost(c)                          ← clip length, access friction
```
Review cost matters: an officer facing 40 candidate cameras needs the list ordered by *expected evidentiary yield per minute of review*, not by distance.

### 5.6 Time & integrity service

**Clock offset estimation.** For any two cameras that observed the same plate, the difference in reported timestamps equals the offset difference plus the true transit time, which the road-network model bounds. Over many such pairs, solve a robust least-squares/MLE problem anchored to one reference clock, rejecting outliers (plate confusion, long dwell times) by RANSAC-style consensus. Result: `clock_offset_ms` per camera with a confidence interval, refreshed continuously.

**Evidence pack export.** On request, for a case ID: the route timeline, per-hop provenance, the crops' hashes, the ledger's hash-chain verification result, the clock-offset values used, and the audit record of who accessed what. This is the artefact the knowledge partners (NFSU) will care about, because it is the difference between a demo and a court exhibit.

### 5.7 Governance console

| Control | Mechanism |
|---|---|
| Purpose limitation | Every query carries a case ID; index-level field masking is enforced by the query planner, not the UI |
| Access control | RBAC + case binding: an officer sees observations tied to their cases plus explicitly sanctioned watchlists |
| Retention engine | Per-department rules enforced at the ledger (auto-expiry jobs, verifiable tombstones) |
| Unmask auditing | Any plate/face reveal is a logged, justified action, exportable to oversight |
| Face handling | Not a default capability. Face analytics only as a case-authorised, retrospective search, never an unattended live watch across the estate |
| Transparency | Standard operating procedure templates, camera-signage recommendations, grievance path for citizens |

### 5.8 Scale & capacity model

Estimates below are explicit so the jury can attack the assumptions, not the conclusion.

| Metric | Centralised approach | CGRR edge-first | Notes |
|---|---|---|---|
| Steady-state WAN from sites | ~160 Gbps (80k × 2 Mbps) | **~0.4 Gbps** (80k × ~5 kbps of events) | ~400× reduction; the single most persuasive number in the deck |
| Central storage growth | ~1.7 PB/day | GB/day of ledger metadata | Raw video stays local under owner retention |
| Clip pull (on demand) | n/a | ~10 MB per 40 s @ 2 Mbps | Pulled per case, audited, TTL-scoped |
| Route query latency | — | P95 < 10 s over 7 days statewide | Ledger partitioned; Viterbi restricted to corridor subgraph |
| Alert latency (edge) | ~3–10 s + WAN backhaul | **P95 < 2 s** | Detection→alert emitted at the edge node |
| Failure model | WAN loss = total blindness | WAN loss = degraded (edge buffers, backfills) | Degraded mode is a first-class state, demonstrated live |

**Capacity discipline.** Shard the ledger by time; restrict Viterbi to corridors (bounded node count); precompute reachability edges nightly; cache per-camera calibration. Inference cost scales with *candidate* cameras (tens), never with estate size (80,000) — that is the entire reason the approach survives the scalability criterion.

---

## 6. Data model (abridged DDL)

```sql
CREATE TABLE camera (
  camera_id        UUID PRIMARY KEY,
  owner_dept       TEXT NOT NULL,
  external_ref     TEXT,
  location         GEOGRAPHY(POINT, 4326) NOT NULL,
  geom_confidence  REAL,
  mount            JSONB,          -- height, azimuth, tilt, roll
  optics           JSONB,          -- fov, focal_px, mp, ir
  fov_polygon      GEOGRAPHY(POLYGON, 4326),
  capability       JSONB,          -- plate_readable, plate_px_at[], class, colour, reid
  retention_days   INT,
  record_mode      TEXT,
  purpose_policy   JSONB
);

CREATE TABLE camera_health (
  camera_id   UUID REFERENCES camera,
  ts          TIMESTAMPTZ,
  state       TEXT,                -- up | degraded | dark | tamper_suspect
  fps REAL, bitrate_mbps REAL, blur_score REAL, exposure_score REAL,
  clock_offset_ms INT, clock_ci_ms INT,
  PRIMARY KEY (camera_id, ts)
);

CREATE TABLE reachability_edge (
  from_camera UUID, to_camera UUID,
  road_m      REAL,                -- map-matched
  travel_med_s INT, travel_p90_s INT,
  PRIMARY KEY (from_camera, to_camera)
);

CREATE TABLE observation (
  event_id    TEXT PRIMARY KEY,
  camera_id   UUID REFERENCES camera,
  ts_anchor   TIMESTAMPTZ NOT NULL,     -- corrected time used by analytics
  ts_device   TIMESTAMPTZ,              -- as reported by the device
  clock_offset_ms INT,
  plate_norm  TEXT,
  plate_raw   TEXT,
  ocr_conf    REAL,
  source      TEXT,                     -- anpr | attribute | reid
  vehicle     JSONB,
  quality     JSONB,
  direction_deg REAL,
  reid_emb    VECTOR(256),
  crop_ref    TEXT,
  prev_hash   TEXT, hash TEXT,
  case_ids    TEXT[]                    -- null until linked to a case
);
CREATE INDEX ON observation (plate_norm, ts_anchor DESC);
CREATE INDEX ON observation USING ivfflat (reid_emb vector_cosine_ops);
```

---

## 7. API surface (illustrative)

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/v1/cameras?bbox=&dept=&capability=plate_readable` | Registry / coverage graph query |
| `GET` | `/v1/coverage?road_segment=&from=&to=` | Realised coverage for a corridor |
| `POST` | `/v1/track` | Vehicle-number query → route with per-hop provenance, gaps, next-best list |
| `POST` | `/v1/search/attributes` | Class + colour + time-window search when no plate exists |
| `POST` | `/v1/watchlist` | Add entry (case-bound, authorised, audited) |
| `GET` | `/v1/alerts?since=` | Alert inbox (edge-originated) |
| `POST` | `/v1/evidence-pack` | Compose court-ready pack for a case; returns manifest + hashes |
| `GET` | `/v1/audit?case_id=` | Who accessed what, when, why |

`POST /v1/track` request/response sketch:

```json
// request
{"plate": "GJ01AB1234", "window": {"from": "2026-09-22T13:00:00+05:30",
 "to": "2026-09-22T18:00:00+05:30"}, "case_id": "FIR-2026-1147"}
// response
{"route": [
  {"hop": 1, "kind": "observed", "camera_id": "b1f2…", "at": "14:12:07",
   "confidence": 0.93, "quality": {"plate_px": 168}, "direction_deg": 41},
  {"hop": 2, "kind": "inferred", "corridor": "SG-HWY-48-N", "from": "14:12:10",
   "to": "14:19:40", "confidence": 0.71,
   "cameras_on_corridor": 41, "anpr_capable_on_corridor": 12},
  {"hop": 3, "kind": "observed", "camera_id": "9c04…", "at": "14:21:02",
   "confidence": 0.88}],
 "gaps": [{"from": "14:21:05", "to": "14:40:00", "corridors": ["COR-A", "COR-B"],
   "next_best": [{"camera_id": "412", "score": 0.62, "why": "plate-readable, on COR-A"},
                 {"camera_id": "419", "score": 0.55, "why": "attribute-capable, COR-B"},
                 {"camera_id": "430", "score": 0.41, "why": "manual review, low light"}]}],
 "integrity": {"clock_offsets_applied": true, "hash_chain": "verified"}}
```

---

## 8. Algorithms (the maths, stated plainly)

### 8.1 Read probability model

```
P(read | x) = σ( β0 + β1·log(plate_px) + β2·(1−blur) + β3·(1−glare)
                + β4·is_night + β5·plate_format_valid + β6·speed_est )
```
Coefficients fitted per camera class on sandbox-injected ground truth. This is what converts "camera exists" into "camera was expected to read, and did not" — the distinction that makes gap analysis defensible.

### 8.2 Path inference

```
P(path) ∝ Π_m P_emit(m) × Π_{m→m+1} P_trans(m→m+1)
```
Decoded by Viterbi; per-hop confidence from forward-backward posterior margins.

### 8.3 Clock alignment

```
minimise Σ_pairs ρ( (t_j − t_i) − (o_j − o_i) − τ̂(i,j) )
```
where `τ̂` is the road-network travel-time estimate and ρ is a robust loss. Anchored to a reference clock; produces offsets with confidence intervals.

### 8.4 Gap scoring

```
yield(c, W) = posterior(corridor in W) × detectability(c, class, hour) / review_cost(c)
```

### 8.5 Coverage score (for the planner module)

```
coverage(segment) = 1 − Π_c (1 − p_cover(c, segment, hour) × p_read(c, hour))
```
where `p_cover` is the probability the FOV/direction constraint is satisfied. Reported per hour band, because night coverage is a different map from day coverage.

---

## 9. Privacy, law and ethics

Gujarat's programme is a public-safety system under judicial and public scrutiny. A pitch that ignores this gets a polite nod and no pilot.

| Legal/ethical question | CGRR answer |
|---|---|
| Legal basis and proportionality (*K.S. Puttaswamy* line of cases) | Purpose-limited to investigation and public safety; processing minimised to events and embeddings; raw video retained by the owning department under its own rule |
| Data minimisation (DPDP Act 2023 principle) | Centre stores derived metadata, not video. No person-level identity is created by default |
| Purpose limitation | Every query carries a case ID; access is case-scoped at the query planner level |
| Storage limitation | Retention-policy engine with auto-expiry and verifiable tombstones per department |
| Accuracy obligation | Uncertainty is *displayed*, not hidden — observed vs inferred, with confidence |
| Security safeguards | Edge buffering, transport encryption, hash-chained ledger, audited clip pulls, least-privilege adapters |
| Accountability | Audit exports for judicial/oversight review; named data controller per department |
| Rights of the data principal | Documented grievance path, signage recommendations at camera sites, no covert live face matching |

**What we deliberately refuse to build:** unattended live face recognition across the estate; cross-department person tracking without a case authorisation; any covert re-identification. This refusal belongs on a slide — it is a differentiator, not a limitation.

---

## 10. Hackathon-day runbook (the test case, minute by minute)

The judging includes *the test case on the government feed*, so the demo must be a live derivation, not a canned animation.

| Time | Action on screen | Point being proved |
|---|---|---|
| 0:00 | Enter the vehicle number given by the jury. Show VAHAN/SARTHI-style enrichment (class, colour, state of issue) and that the search strategy adapts to it | Database correlation is functional, not decorative |
| 0:20 | Ask for the state's camera estate: show the registry live — total cameras, alive %, plate-readable %, night-capable % | Model 1 is real, populated and queryable on **their** feeds |
| 0:50 | Query the route. Show reads arriving as `observed` hops, and inferred corridor filling between them | The day test is answered on their feeds, live |
| 2:00 | Open a gap window: show the two plausible corridors and the ranked "check next" camera list with reasons | The feature no other team has — and the one an officer will actually use |
| 3:00 | Export the evidence pack: hash chain verified, clock offsets disclosed, audit entry written | Court-readiness, chain of custody, NFSU-relevant |
| 4:00 | Kill the WAN link for the demo node, show degraded-mode buffering and backfill, restore link, show the ledger healed | Resilience, maturity, honest engineering |
| 4:30 | Show the bandwidth numbers from §5.8 as a live counter of bytes ingested | Scalability argument, quantified |

**Pre-demo checklist.** Feed adapters warm and reconnecting; clock offsets estimated on at least 100 paired observations; coverage graph loaded for the demo geography; plate-readability envelopes computed for every sandbox camera; ledger hash verification green; degraded-mode toggle tested; a synthetic plate injected 15 minutes earlier so at least one clean route exists even if the venue's live traffic is quiet — and this injection disclosed if asked (credibility is scoring criterion *quality of analytics output*).

---

## 11. Scoring-area coverage matrix

| Judged area | How CGRR addresses it | Evidence to show |
|---|---|---|
| Test case on the government feed | Live route with timestamped, location-wise history, on their feeds | Live query in the runbook, §10 |
| Solution presentation | Uncertainty-forward narrative; bandwidth arithmetic; explicit limitations | Deck: 4 numbers, 1 diagram, 1 honest limitations slide |
| Solution architecture & HLD quality | 6-layer architecture, component specs, DDL, API, algorithm appendix | §§4–8, plus this document as the HLD |
| Maturity of the working platform | Running registry, adapters, edge node, ledger, console, degraded mode | All demonstrated live, not mocked |
| Quality of video analytics output | Quality-gated events, calibrated read probability, rectification-first OCR, fuzzy plate matching | Read-rate table from injected ground truth |
| Scalability / PoC readiness for ~80,000 cameras | Edge-first ingest, event-only centre, corridor-restricted inference, capacity model | §5.8 counters + scaling argument |
| Completeness of submission | PPT + HLD + own-feed demo + government-feed demo + output report + repo | §18 checklist |
| *Bonus:* hybrid architecture | Edge + centre split, federation over existing VMSs | Architecture diagram |
| *Bonus:* cross-camera tracking | Viterbi path inference with ReID continuity on non-ANPR cameras | Gap/route demo |
| *Bonus:* edge processing | Per-site node with store-and-forward | Degraded-mode demo |
| *Bonus:* automated alerts | Edge-derived alert rules (watchlist hit, correlative event) with P95 < 2 s | Alert inbox in demo |

**Mandatory-model compliance:** Model 1 covered as the coverage graph (§5.1); combined with federation, hybrid edge analytics, cross-camera tracking and automated alerting — satisfying "Model 1 plus one or more models" and the hybrid allowance.

---

## 12. Validation & measured claims

No accuracy number goes on a slide unless the harness that produced it is described.

| Metric | Definition | Target |
|---|---|---|
| Plate read rate | Correct plate / vehicles passing with a plate-readable envelope | Report per camera class and per hour band; no single global figure |
| Confidence calibration | Reliability diagram for read confidence | Within ±5% on 90% confidence band |
| Route reconstruction F1 | Correct intermediate cameras found / all true cameras | ≥ 0.8 on injected routes, with gaps reported rather than hallucinated |
| Gap precision | Share of declared gap windows that truly contained no read | ≥ 0.95 (false "no evidence" claims are costly) |
| Clock offset error | Estimated vs injected offset | P95 ≤ 250 ms |
| Alert latency | Detection → alert delivery | P95 < 2 s at the edge |
| Route query latency | Query → rendered route, 7-day window | P95 < 10 s |
| Degraded-mode recovery | Events lost when a link drops 5 min | 0 (backfilled) |

**Harness.** A synthetic route injector pushes plates along known corridors through the sandbox feeds (or a recorded replica) and scores the system end-to-end. Ground truth lives outside the pipeline. This is the only honest way to claim numbers from a hackathon feed.

---

## 13. Implementation plan (sandbox phase, 4 weeks)

| Week | Deliverable | Done when |
|---|---|---|
| 1 | Registry + GIS coverage graph; adapters for RTSP/HLS/WebRTC of the sandbox; heartbeat and health | Every sandbox camera appears with geometry, capability vector, live health |
| 1–2 | Edge node: detector + rectification + OCR + quality gate + event emitter with hash chain | Events flow from all reachable sandbox sites; ledger verifies |
| 2 | Ledger + plate/fuzzy/vector indices; query API | A plate query returns time-ordered reads in < 1 s |
| 2–3 | Clock alignment service; reachability edge precompute; read-probability calibration | Offsets estimated for ≥ 90% of cameras with CIs |
| 3 | Viterbi route reconstruction + confidence badges + gap analyser + next-best-camera ranker | Injected routes reconstructed with F1 ≥ 0.8 and gap precision ≥ 0.95 |
| 3–4 | Console: route explorer, alert inbox, evidence-pack export, audit view | An officer-style walkthrough completes without developer intervention |
| 4 | Degraded mode, capacity counters, runbook rehearsal | WAN-kill test passes; demo runs twice cleanly |

**Team shape (4–6 people):** 1 CV/analytics, 1 backend/data, 1 GIS/graph, 1 frontend, 1 platform/edge (part-time), 1 presenter-writer who owns the deck and the runbook from day one. The writer role is not optional — one judged criterion is literally the presentation.

---

## 14. Technology stack and why

| Layer | Choice | Why this, not the alternative |
|---|---|---|
| Detection / OCR | Small YOLO-class detector + CRNN/EasyOCR-family recogniser, quantised (ONNX/TensorRT) | Runs on shared gateways; per-camera GPU hardware does not scale to 80,000 |
| Edge runtime | Containerised service, ring buffer on disk, store-and-forward | Survives Panchayat-grade links |
| Ingest / adapters | GStreamer/FFmpeg pipelines with explicit reconnect state machine; ONVIF + GB28181 + vendor SDKs | Legacy DVRs are the reality, not a corner case |
| Ledger store | PostgreSQL + Timescale-style partitioning; pgvector for ReID | Operational familiarity for government IT, SQL governance hooks, no exotic ops burden |
| Graph / reachability | Precomputed edges in Postgres; OSRM/Valhalla for road travel times | Avoids a graph database whose only benefit here is fashion |
| Geospatial | PostGIS | Mature, auditable, standard |
| Messaging | NATS/MQTT at the edge, queued at the centre | Low footprint on constrained sites |
| Console | Web app; map + timeline split view | Timeline, not map alone — the officer's artefact is a chronology |
| Packaging | Offline-capable container bundle, per-department deployment profile | Government data-centre reality; no forced cloud tenancy |

---

## 15. Risks and honest limitations

| Risk | Impact | Mitigation / statement |
|---|---|---|
| Night-time read rates are far lower than demos imply | Route has long inferred stretches | This is why inference and gaps exist; report per-hour-band read rates, never a single flattering number |
| Two-wheelers and non-standard plates | Systematic misses | Class-aware plate formats; explicitly report the 2W capability gap in the estate |
| Poor or absent GIS data for many cameras | Coverage graph degrades | Commissioning workflow: field app to capture mount/optics; mark low-confidence geometry and widen uncertainty accordingly |
| Misidentification (wrong vehicle, similar plate) | Investigation harm | Fuzzy matching **never** auto-confirms: near-matches are ranked candidates with confidence, confirmed only by an officer; visual crop always shown |
| Clock drift on cheap recorders | Wrong timeline | Estimated offsets with CIs, disclosed in the evidence pack |
| Vendor SDK licensing and NVR channel limits | Integration friction | Adapter abstraction; fall back to sub-stream RTSP where SDK licensing blocks |
| Legal objection on proportionality | Deployment stall | Governance console + refusal list (§9) presented as architecture, not policy prose |
| Team scope creep | Incomplete mandatory items | Mandatory-first build order; bonus items only once the day test passes end-to-end |

**What this system cannot do, stated plainly:** it cannot recover a vehicle that never passed a readable camera; it cannot make a grainy 1 MP night feed forensically useful; and it cannot decide for an officer what a sighting means. It narrows search from thousands of cameras to a handful with stated confidence — that is the whole claim.

---

## 16. Why this beats the conventional approach (jury rebuttal card)

| Jury objection | CGRR answer |
|---|---|
| "Why not just build a central VMS like everyone else?" | 160 Gbps and 1.7 PB/day (§3.3, estimates stated). Federation is the only deployable answer, and the mandatory Model 1 is designed to enable exactly that |
| "Your analytics are less accurate than vendor X" | We do not claim otherwise. We claim our *conclusions* are more truthful: calibrated confidence, visible gaps, ranked manual follow-up |
| "This is just ANPR plus a map" | ANPR supplies observations; the product is the coverage graph, the inference, the gap worklist and the integrity chain. Remove any one and the route is unusable in an investigation |
| "Can it handle 80,000 cameras?" | Inference cost scales with corridor candidates (tens), not estate size; steady-state centre ingest is events, not pixels |
| "Isn't this mass surveillance?" | Centre holds derived metadata; raw video stays with owners; case-scoped access; audited unmasking; no live face matching by design |

---

## 17. Beyond the hackathon

### 17.1 Pilot path
Regional pilot on 500–1,000 cameras across 2–3 departments (one urban, one highway, one rural Panchayat cluster) for 90 days, measuring the §12 metrics against departmental baselines of manual CCTV review time per case.

### 17.2 Procurement shape
Software licence per camera-managed plus edge appliance supply, or a managed-service model per district. Both are compatible with a government rate-contract.

### 17.3 Adjacent modules built on the same foundation
1. **Coverage planner** — using §8.5, recommend the next 500 camera locations by marginal realised coverage per rupee, weighting crime hotspots and incident history. Pure decision support, no new data collection.
2. **Sensor trust & maintenance** — tamper, defocus, displacement and drift detection with tickets per department; "was camera X working at time T?" becomes a one-second query, which is exactly the question defence counsel asks.
3. **Cross-case pattern discovery** — the same plate or vehicle appearance recurring across unrelated cases, surfaced as a lead for investigators (with human review mandatory).
4. **Event-alert pack** — crowd build-up, wrong-way movement on highways, abandoned vehicle, blackout at a camera.

### 17.4 The natural product sentence
*"Sentinel turns 80,000 cameras from a video wall into an evidence engine: ask for a vehicle, get its route, its confidence, the gaps, and the ten cameras to check next — with a timeline you can defend in court."*

---

## 18. Submission checklist (what the programme actually asks for)

| Required item | Where it comes from in this document |
|---|---|
| Solution presentation (PPT/PDF) | Sections 1, 3, 4, 9, 10, 11, 16 condensed into ~12 slides |
| Technical proposal / high-level design | Sections 4–9, 13–14 (this file serves as the source) |
| 2–3 minute demo on own feed | §10 runbook, own recorded/simulated route |
| Demo on government feed + output report | §10 runbook live, plus §12 metrics report |
| Optional hosted URL / repository | Deploy the console; link the repo, README with a one-command sandbox bring-up |
| Eligibility documents | Category 1 needs DPIIT recognition for startups / institutional proof for students; Category 2 needs incorporation documents — confirm on the portal |

---

## 19. Glossary

| Term | Meaning |
|---|---|
| ANPR | Automatic Number Plate Recognition — detection + OCR of plates |
| Coverage graph | Cameras as nodes with FOV geometry and travel-time reachability edges |
| Detectability | Probability a given camera reads a given vehicle class in a given hour |
| Gap window | Time interval with no observation where the vehicle plausibly travelled |
| HMM/Viterbi | Hidden Markov Model decoded by dynamic programming; here, over cameras |
| Map matching | Snapping noisy position observations to a road network — repurposed here for cameras |
| Plate-readable envelope | Distance band in which a plate occupies ≥ ~130 px, so OCR can work |
| Realised coverage | Fraction of a road segment actually covered by capable cameras, per time band |
| ReID | Re-identification embedding used to associate the same vehicle across cameras |
| Store-and-forward | Edge buffering so evidence survives link outages |
| Evidence pack | Court-oriented export: timeline, provenance, hashes, offsets, audit record |

## 20. Sources

Programme facts, prize structure, model list, judging areas and the hackathon-day test are drawn from the Sentinel portal (`sentinel.gujarat.gov.in`) as reported through i-Hub Gujarat, Dhirubhai Ambani University and NFSU programme communications, and from press coverage in The Indian Express, The New Indian Express, Hindustan Times and The News Mill (Aug 2026). Where a figure differs between sources (notably the prize pool: ₹37 lakh reported in press art, ₹51 lakh in the portal-derived breakdown), verify it on the portal before submitting. All bandwidth, storage and accuracy figures in this document are **our estimates with stated assumptions**, not programme-published values.
