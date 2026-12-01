# Project Document 2 — Sentinel Copilot (Investigation Copilot with Case-Linkage Intelligence)

**Programme:** Gujarat Police CCTV Integration & AI Hackathon (Sentinel) — unify 80,000+ cameras across 26 departments into one analytics platform, correlate feeds with VAHAN, SARTHI, eGujCop, AFIS and NAFIS, and deliver real-time alerts.
**Organiser / partners:** Gujarat Police (Home Department) with i-Hub Gujarat; NFSU and Dhirubhai Ambani University as knowledge partners.
**Category fit:** Category 1 (students, researchers, academics, DPIIT-recognised startups) or Category 2 (companies, integrators, LLPs).
**Relationship to the other document:** independent, standalone pitch. It shares the mandatory Model 1 foundation described in `01-coverage-graph-route-reconstruction.md` but competes on a different axis — the investigator's workflow and the case file, rather than sensor-network reconstruction. Appendix B compares them.
**Version:** 1.0.

> **Timeline note.** As of 27 Sept 2026 this edition's published schedule has run its course (submissions closed 15 Sept; Grand Finale 22–23 Sept at i-Hub; results 23 Sept). This document is therefore written as a submission-ready spec for the next round, a next edition, or an adjacent public-safety challenge — and as a build spec if you decide to ship it regardless of programme timing. Confirm all programme figures on the Sentinel portal before submitting; press and aggregator sources disagree on the prize pool (₹37 lakh vs ₹51 lakh).

---

## 1. Executive summary

### 1.1 One-paragraph pitch

The programme's technical brief is about cameras. Its *organisational* problem is about people: 80,000 cameras will produce so many candidate hits that a constable already drowning in manual DVR review will ignore the system entirely. Sentinel Copilot attacks the human bottleneck. An investigator asks a question in **Gujarati, Hindi or English** — *"yesterday evening, white Swift near Nikol, two occupants"* — and receives a compiled answer: candidate evidence from the relevant cameras, assembled into the **case file** rather than a chat window, with every item's provenance and confidence attached. Its second half is the part no vendor ships: a **case-linkage engine** that notices when the same plate or vehicle appearance keeps turning up across *unrelated* FIRs — the modus-operandi pattern a human cannot see across districts — and surfaces it as a *lead*, statistically controlled, explainable, and requiring officer sign-off before it means anything. The product sentence is short: **Sentinel Copilot turns 80,000 cameras into one investigator's assistant, and turns the case file into the query interface.**

### 1.2 At a glance

| Item | Value |
|---|---|
| Idea name | **Sentinel Copilot** |
| Tagline | *Ask in your own language. Get evidence, not video.* |
| Core thesis | At this scale, recall is not the bottleneck — **triage** is. Value accrues to the system that converts vast camera data into a small number of defensible, case-filed leads. |
| Mandatory model covered | Model 1 (Centralised CCTV Registry & GIS Foundation) — as the address space for every query, not an asset list |
| Additional models | Cross-database correlation (VAHAN/SARTHI/eGujCop/AFIS/NAFIS), automated alerting, hybrid edge analytics, cross-camera search |
| Bonus items hit | Hybrid architecture, cross-camera tracking, edge processing, automated alerts |
| Primary day-test answer | Vehicle number → route with timestamped, location-wise history, delivered as a *spoken or typed question* and returned as a case-ready chronology |
| Differentiator no other team will ship | **Cross-case linkage with statistical control + explainable leads**, and NL querying in Gujarati/Hindi/English that compiles to typed spatio-temporal queries |
| Hard governance stance | Linkage output is a *lead*, never a conclusion. No automated accusation. Mandatory officer sign-off, false-discovery control, full explanation for every surfaced link (§5.3, §9) |
| Honest dependency | The Copilot sits above analytics. It needs working detection/ANPR and a registry to be useful at all — §6 states exactly how much, and how it degrades gracefully |

### 1.3 Why this is a genuinely different pitch

Every other team will present a *pipeline*: cameras → model → hit list. That is a technology. Investigators do not buy technology; they buy **time saved per case** and **evidence that survives court**. Copilot is designed around three questions an actual police station asks daily:

1. *"Do we have this vehicle on camera anywhere?"* → query, not browsing.
2. *"Put it in the case file so I can act on it."* → dossier, not screenshots on WhatsApp.
3. *"Have we seen this pattern before?"* → linkage, not intuition.

Only the third is genuinely novel in this market, and it is the one that changes outcomes — repeat-offender patterns across jurisdictions are exactly what a human investigator cannot see, and exactly what a graph can.

---

## 2. Problem statement and the operational reality behind it

### 2.1 What the programme asks for
Unify 26 departments' CCTV into one platform; correlate live feeds with VAHAN, SARTHI, eGujCop, AFIS and NAFIS; apply AI to identify persons, vehicles and events of interest; generate real-time alerts; scale to 80,000+ cameras; work on live feeds served as RTSP/WebRTC/HLS that cannot be downloaded. Judged areas are listed in §11, and on hackathon day each team is handed **a vehicle number** and must produce the vehicle's **full route with a timestamped, location-wise movement history**.

### 2.2 The problem the brief does not state
Gujarat has thousands of investigating officers handling tens of thousands of cases a year. CCTV review today means: an officer travels to a site, requests a DVR extract, waits, scrubs hours of footage at 4× speed, screenshots something, and carries it in a phone gallery. Add 80,000 integrated cameras and a working detector, and the officer does not gain a tool — they gain a **firehose of candidate hits**, most of which are irrelevant, none of which is in the case file.

Symptom list from that reality:

| Observed bottleneck | Consequence |
|---|---|
| Manual DVR review per case (hours to days) | Cases age out before evidence is found |
| Evidence lives outside the case record (phone gallery, pen drive, WhatsApp) | Chain of custody breaks; defence challenges admissibility |
| Hits are unranked alerts | Alert fatigue; the system gets muted within weeks |
| Cross-jurisdiction patterns invisible | Repeat offenders are treated as first-timers per district |
| Querying requires knowing the tool | Investigators under-use expensive infrastructure |

**Conclusion:** the deployment risk of this programme is not model accuracy. It is **adoption**. A system that does not fit the case workflow will be installed, demonstrated once, and forgotten.

---

## 3. Core insight: three shifts

> **Shift 1 — From browsing to compiling.** An investigator should not navigate a UI; they should state an intent in natural language, and the system should *compile* it into a typed spatio-temporal query over the registry and the observation index.
>
> **Shift 2 — From hits to case files.** Every result lands in the case record with provenance, hash verification and custody trail. The unit of output is not a detection; it is a **dossier item**.
>
> **Shift 3 — From detection to linkage.** The highest-value intelligence in an 80,000-camera estate is not a single sighting. It is the *repetition* — the same plate, the same vehicle appearance, the same two vehicles travelling together — recurring across otherwise unrelated cases. Make that computable, statistically controlled, explainable, and officer-signed-off.

Everything below exists to serve those three shifts.

---

## 4. Solution overview

### 4.1 Architecture

```
┌──────────────────────────────────────────────────────────────────────────────┐
│ L6  Investigator surfaces                                                    │
│     Ask bar (text/voice, Gujarati·Hindi·English) · Case timeline · Map       │
│     Lead inbox (linkage) · Alert inbox · Dossier composer · Audit viewer     │
├──────────────────────────────────────────────────────────────────────────────┤
│ L5  Copilot services                                                         │
│     NL query compiler → typed query plan                                     │
│     Case-linkage engine (co-occurrence · co-travel · sequence · MOTIF)       │
│     Explanation generator (why this lead, feature by feature)                │
│     Dossier composer (case-ready, provenance-complete)                       │
├──────────────────────────────────────────────────────────────────────────────┤
│ L4  Case graph                                                               │
│     Nodes: case/FIR · vehicle/plate · observation · location · officer ·     │
│            link-lead                                                         │
│     Edges: seen_at · registered_to · appears_in · co_travels · linked_to     │
│     Persisted, queryable, auditable; every edge carries its evidence         │
├──────────────────────────────────────────────────────────────────────────────┤
│ L3  Observation & coverage layer                                             │
│     Model 1 registry + GIS coverage graph · observation ledger               │
│     (plate, attributes, ReID embeddings, quality, hash chain, clock offsets) │
├──────────────────────────────────────────────────────────────────────────────┤
│ L2  Federation & adapters                                                    │
│     Existing departmental VMS/DVRs (ONVIF · GB28181 · RTSP · vendor SDKs)    │
│     Custody stays local; on-demand audited clip broker                       │
├──────────────────────────────────────────────────────────────────────────────┤
│ L1  Edge analytics nodes                                                     │
│     Detection · plate OCR · attributes · embeddings · store-and-forward      │
└──────────────────────────────────────────────────────────────────────────────┘
```

Layers L1–L3 are the shared foundation (documented fully in the companion project document). **This document specifies L4–L6**, because that is where Copilot's contribution and its novelty sit.

### 4.2 Ask-to-answer flow

```
"kal shaam, Nikol ke paas, safed Swift, do log"          (typed or spoken)
        │
        ├─(1) ASR (if voice) + language ID + intent classification
        │        intents: track_vehicle · find_vehicle · find_person_attr ·
        │                 case_timeline · look_for_pattern · check_coverage
        │
        ├─(2) SLOT FILLING → typed slots
        │        time: yesterday 16:00–21:00  place: Nikol (geocoded + radius)
        │        vehicle: class=car, colour=white, model≈Swift (soft)
        │        occupants: 2 (person-attribute analytics; capability-gated)
        │        case_id: auto-attached from the officer's active case
        │
        ├─(3) CLARIFY ONLY IF IT MATTERS
        │        "2 cameras in that radius are night-capable. Widen to 3 km?" ← one tap
        │
        ├─(4) QUERY PLAN compiled to SQL/graph + vector predicates
        │        (never free-form text into the database; always a typed plan)
        │
        ├─(5) EXECUTION with coverage-aware pruning
        │        skip cameras that provably could not have seen it (FOV geometry,
        │        direction, plate-readable envelope) → results in seconds, not hours
        │
        ├─(6) RANK: relevance × evidentiary weight
        │        (visual match, time fit, quality gate, corroboration across cameras)
        │
        ├─(7) ANSWER CARD + DOSSIER OPTION
        │        thumbnails, clips, per-item provenance, "add to case file"
        │
        └─(8) DOCUMENT EVERYTHING
                 query text, compiled plan, results viewed, officer identity,
                 case ID, timestamps → audit log (also visible to oversight)
```

### 4.3 What the officer experiences

| Moment | Before Copilot | With Copilot |
|---|---|---|
| "Do we have this vehicle?" | Phone the control room, wait, hope | Ask; ranked answer in seconds with *why* |
| Reviewing footage | Scrub 6 hours at 4× | Watch 90 seconds of ranked candidate clips |
| Building the case | Screenshots, pen drive, manual timeline in a Word file | One-click dossier with provenance and hashes |
| Finding a pattern | Impossible across districts | Lead inbox: *"this plate appears in 3 theft cases in 2 districts"* |
| Defending it in court | "Sir, I saw it in the video" | Chronology, offsets disclosed, hash chain verified, custody logged |

---

## 5. Component specification (the novel layers)

### 5.1 Natural-language query compiler

**Why a compiler and not an LLM-to-SQL prompt.** Government systems must be auditable. Every answer has to be reproducible from a recorded plan. A prompt that emits SQL is neither reviewable nor safe. The Copilot therefore separates *understanding* from *execution*:

| Stage | Mechanism | Guardrail |
|---|---|---|
| Language ID + ASR | Multilingual ASR (Gujarati, Hindi, English, mixed "Gujlish") | Officer sees the transcript and can edit before execution |
| Intent classification | Small fine-tuned classifier over 6 fixed intents | Unknown intent → ask, never guess |
| Slot extraction | Fine-tuned NER/quasi-LLM extraction into a **fixed schema** | Only declared slots; no free text reaches the database |
| Geocoding | Gazetteer + police-station beats + landmark aliases ("Nikol", "Ring Road chowkdi") | Ambiguity resolved by disambiguation card |
| Plan compilation | Slot schema → typed query plan (SQL + vector predicates) over the case graph | Deterministic; stored with the answer; re-runnable |
| Coverage pruning | Coverage graph prunes impossible cameras before search | The performance trick: search tens, not eighty thousand |
| Clarification policy | Ask only when the marginal answer changes materially | Bounded to one question per query |

**Plan object (abridged):**

```json
{
  "plan_id": "qp_91f3",
  "intent": "find_vehicle",
  "time": {"from": "2026-09-26T16:00+05:30", "to": "2026-09-26T21:00+05:30"},
  "space": {"center": [23.0445, 72.6384], "radius_m": 2000, "source": "landmark:Nikol"},
  "vehicle": {"class": "car", "colour": "white", "model_soft": "Swift"},
  "person": {"count": 2, "capability_required": "person_attr"},
  "coverage_prune": true,
  "rank": {"weights": {"visual": 0.4, "temporal_fit": 0.25, "quality": 0.2, "corroboration": 0.15}},
  "case_id": "FIR-2026-1147",
  "compiled_sql": "…",
  "auth": {"officer_id": "…", "scope": "case_bound"}
}
```

### 5.2 Case graph (L4)

The case graph is what makes Shift 2 and Shift 3 possible, and it is the reason this idea is not just a chat UI.

**Node types:** `Case(FIR)`, `Vehicle(plate)`, `VehicleAppearance(ReID cluster)`, `Observation`, `Location`, `Officer`, `PersonAttributeCluster`, `LinkLead`.

**Edge types with evidence payloads:**

| Edge | Meaning | Evidence carried |
|---|---|---|
| `seen_at` | Observation → Location/Camera | confidence, quality gates, clock offset applied |
| `registered_to` | Vehicle → VAHAN record | owner class (never personal data in the analytics layer), vehicle attributes |
| `appears_in` | Vehicle/Appearance → Case | linking method, officer who confirmed, timestamp |
| `co_travels` | Vehicle ↔ Vehicle | number of co-movements, time gaps, spatial overlap |
| `linked_to` | Case ↔ Case | feature decomposition, statistical score, review state |

**Contains no accusation.** A `linked_to` edge is a *hypothesis awaiting human review*, and it carries the officer's decision as a field: `pending | confirmed_lead | dismissed`.

### 5.3 Case-linkage engine (the centrepiece)

Four detectors, each producing *explainable* leads:

**5.3.1 Co-occurrence linkage.** A plate appears in the temporal-spatial neighbourhood of more than one case.

```
Independence baseline:  P(plate seen near case) = (observations of plate × case area-time)
                                                  ÷ (total observation-time across estate)
Lift           L = observed_co_occurrences ÷ expected_co_occurrences
Surprise       S = −log10 P(X ≥ observed | Poisson(λ = expected))
```
Rank by `S`, then **control the false discovery rate across all leads** with Benjamini–Hochberg (q = 0.05), because a graph over thousands of cases and millions of observations will manufacture coincidences on its own. This control step is the single most important line of code in the linkage engine, and it belongs on a slide: *"we suppress links that statistics cannot justify."*

**5.3.2 Co-travel / convoy detection.** Two vehicles repeatedly travelling together on camera sequences (adjacent hops within plausible time windows, across multiple occasions).

```
score = Σ_occasions log P(two vehicles in same sequence | independent travel)
Occurrences ≥ 3 across ≥ 2 days  → lead
```

**5.3.3 Sequence / motif detection.** Ordered camera patterns matching a known modus operandi (e.g. two-wheelers entering a market corridor and leaving in the opposite direction within 12 minutes; repeated night-time passes of a school zone).

```
motif = (camera sequence pattern, time-of-day band, class, direction)
match if sequence similarity ≥ θ and occurrence count ≥ k
```

**5.3.4 Cross-case appearance linkage.** ReID appearance clusters appearing in multiple cases — explicitly labelled as *weak* evidence, never sufficient alone, because appearance matching produces false positives that harm innocent people. Copilot ranks these below plate-based links and requires officer confirmation to promote them.

### 5.4 Explanation generator

Every lead ships with a feature decomposition an officer can read and a court can tolerate:

```
Lead L-4471  (status: pending review)          score 0.83   FDR-adjusted q=0.021
─────────────────────────────────────────────────────────────────────────────
Why we think this:
  • Plate GJ01AB1234 was read at camera 9c04 (Nikol Ring Rd) 41 min after
    FIR-2026-1147's reported time, 380 m from the reported location.
  • The same plate appears near 2 further FIRs (1147, 1263, 1301) in the
    last 45 days; expected by chance: 0.4 times. Observed: 3.
  • Vehicle attributes consistent across all 3 (white hatchback, VAHAN class: car).
What we are NOT saying:
  • This does not establish involvement. No facial or personal data is used.
  • 1 of 3 sightings has OCR confidence below 0.85; treat the middle hop as
    probable, not confirmed.
Next action: officer review of 2 clips (total 47 s) — links rejected here are
suppressed and the rejection is recorded.
```

That "What we are NOT saying" block is not decoration. It is the mechanism that keeps a statistics-driven tool from quietly becoming an accusation engine — and, in a jury room, it signals engineering maturity that no competitor slide will match.

### 5.5 Watchlist and alerting (human-in-the-loop)

| Rule | Design |
|---|---|
| Entry requirements | A watchlist entry must be case-bound or court-ordered, with a named authorising officer and an expiry |
| Entry types | Vehicle plate (operational), stolen vehicle (VAHAN/MV Act flows) |
| Person entries | Only where legally authorised; never created by the linkage engine |
| Alerts | Edge-derived where possible (P95 < 2 s); alert payload includes reason, source case, and the authorisation reference |
| Feedback | Every alert's disposition (actioned / not relevant / false) is recorded and feeds threshold tuning |
| Suppression | Auto-expiry, review-date reminders, and an audit export of all entries and hits |

### 5.6 Dossier composer

Turns a set of candidate observations into a case-ready artefact:

* chronology with per-item provenance (camera, department, timestamp, clock offset applied, OCR confidence, quality gates);
* map annexure and corridor reconstruction where relevant;
* clip manifest with SHA-256 hashes and the ledger's hash-chain verification result;
* chain-of-custody log (who accessed, when, under which case ID);
* an eGujCop-compatible write-back path so the dossier is *part of the record*, not an attachment;
* an explicit uncertainty section — because a dossier that overstates certainty is a liability for the prosecution that filed it.

---

## 6. Honest dependency and graceful degradation

Copilot is a *layer*. This is stated openly, because a jury will ask within the first two minutes.

| Foundation capability | What Copilot needs | If the foundation is weak | Copilot's answer |
|---|---|---|---|
| Registry (Model 1) | Camera geometry + capability | Only partial geometry | Widen uncertainty, mark low-confidence geometry, degrade coverage pruning to bbox search |
| ANPR | Plate reads with quality scores | Low read rate at night | Fall back to attribute + ReID search; report per-hour capability honestly; expose gaps rather than pretending |
| Person analytics | Attribute-level only | Not available on most cameras | Person queries return "capability unavailable in this radius" instead of empty results — an empty result set is a lie when the camera simply could not see |
| eGujCop access | Read path for case metadata | Sandbox has no live FIR feed | Case graph runs on imported case metadata / synthetic FIRs for the demo, clearly labelled |

The third row is the design ethos in one line: **"no results" and "we could not look" must never be the same screen.**

---

## 7. Data model (abridged DDL, novel tables)

```sql
CREATE TABLE case_node (
  case_id      TEXT PRIMARY KEY,
  firs_no      TEXT, station TEXT, district TEXT,
  crime_type   TEXT, opened_at TIMESTAMPTZ,
  location     GEOGRAPHY(POINT,4326),
  status       TEXT
);

CREATE TABLE case_graph_edge (
  edge_id       BIGSERIAL PRIMARY KEY,
  src_type TEXT, src_id TEXT,
  dst_type TEXT, dst_id TEXT,
  edge_type TEXT,          -- seen_at | registered_to | appears_in | co_travels | linked_to
  score     REAL,
  evidence  JSONB,         -- feature decomposition, counts, confidences
  review_state TEXT,       -- pending | confirmed_lead | dismissed
  reviewed_by  TEXT, reviewed_at TIMESTAMPTZ,
  created_at   TIMESTAMPTZ DEFAULT now()
);
CREATE INDEX ON case_graph_edge (src_type, src_id, edge_type);
CREATE INDEX ON case_graph_edge (dst_type, dst_id, edge_type);

CREATE TABLE link_lead (
  lead_id     TEXT PRIMARY KEY,
  detector    TEXT,        -- co_occurrence | co_travel | motif | appearance
  case_ids    TEXT[],
  score       REAL, surprise REAL, q_value REAL,
  explanation JSONB,
  status      TEXT,        -- pending | confirmed_lead | dismissed
  suppressed  BOOLEAN DEFAULT FALSE
);

CREATE TABLE query_audit (
  query_id   TEXT PRIMARY KEY,
  officer_id TEXT, case_id TEXT,
  raw_text   TEXT, transcript TEXT, language TEXT,
  plan       JSONB,        -- the compiled, reproducible plan
  result_ids TEXT[],
  created_at TIMESTAMPTZ DEFAULT now()
);
```

---

## 8. API surface (illustrative)

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/v1/ask` | NL/voice question → compiled answer card + plan id |
| `POST` | `/v1/plan/run` | Re-run a stored plan (reproducibility, audit) |
| `GET` | `/v1/case/{id}/timeline` | Case chronology built from the case graph |
| `GET` | `/v1/case/{id}/leads` | Ranked linkage leads with explanations |
| `POST` | `/v1/leads/{id}/review` | Officer confirm/dismiss (recorded, suppresses future re-raising) |
| `POST` | `/v1/dossier` | Compose case-ready dossier + hashes + custody log |
| `POST` | `/v1/watchlist` | Case-bound entry with authorisation reference |
| `GET` | `/v1/audit/query?case_id=` | Every query touching this case, by whom, when |

---

## 9. Law, ethics and the specific risks of linkage

Linkage is powerful and dangerous. A statistical engine that says "this vehicle keeps appearing near thefts" can end someone's life if it is wrong and treated as truth. The design answers this with four hard rules.

| Risk | Mitigation (built, not promised) |
|---|---|
| False association harming an innocent person | FDR control (§5.3.1), minimum-evidence thresholds per detector, appearance-based links downgraded and never standalone |
| Automation bias — officers trusting the score | Every lead displays its feature decomposition and its uncertainty; no numeric score is displayed without the reasoning |
| Silent re-raising of dismissed leads | Dismissals are stored and suppress re-raising; only new evidence reopens a lead, with a note saying so |
| Deployment drift toward mass surveillance | No live face matching; no person watchlists created by the analytics layer; every unmask is an audited action |
| Purpose creep across departments | Case-scoped access enforced in the query planner; cross-department access requires an authorised linkage request |
| DPDP Act 2023 compliance | Data minimisation (derived metadata, no central raw video), purpose limitation (case IDs), storage limitation (retention engine), accuracy (uncertainty displayed), security (hash-chained ledger, least privilege), accountability (audit exports for oversight) |
| Proportionality (*Puttaswamy* line) | Documented purpose, necessity and least-intrusive-means statements ship with the pilot proposal, not after it |
| Presumption of innocence | The UI language never asserts involvement: *"appears near"*, *"consistent with"*, *"not established"* — wording is a designed artefact with a review owner |

**Red-team test in the demo:** deliberately query a *similar but different* plate (edit distance 1) near a case, and show that the system returns it as a **low-confidence candidate requiring confirmation**, not a link. Showing a system refusing to over-claim is more persuasive to a police jury than another accuracy number.

---

## 10. Hackathon-day runbook (vehicle number → route, the Copilot way)

The judged test is a vehicle route with timestamped, location-wise history. Copilot answers it as a *question*, then demonstrates what no one else has.

| Time | On screen | What it proves |
|---|---|---|
| 0:00 | Jury hands over a vehicle number. Officer (or presenter) **speaks** the query in Gujarati: *"a gaadi kaal sanje kyaan gayi?"* | Multilingual, voice-first access for real stations |
| 0:25 | Transcript shown and editable; intent and slots displayed — the machine understood the *time window* implicitly and offers one clarification about radius | Understanding is inspectable, not a black box |
| 0:50 | Compiled plan shown (plan id, slot object, coverage pruning on); answer returns ranked observations | Reproducible, auditable querying |
| 1:40 | Route rendered: observed hops solid, inferred hops faded, gaps amber, next-best cameras listed | The day test answered on their live feeds |
| 2:40 | **Lead inbox**: show a linkage lead built from the sandbox's injected synthetic cases — explanation block open, FDR q-value visible, "what we are NOT saying" visible | The differentiator: pattern discovery with statistical control and honest framing |
| 3:40 | Officer reviews two links: one confirmed as lead, one dismissed; both decisions recorded; dismissed lead is suppressed on refresh | Human-in-the-loop is real, and rejection sticks |
| 4:20 | Compose the dossier: hashes verified, clock offsets disclosed, custody log written, eGujCop-compatible write-back path shown | Case-filing, admissibility, chain of custody |
| 5:00 | Audit view: every query and access against this case, in order | Accountability surface exists |
| 5:30 | Adversarial beat: query a plate one character off — system returns a *candidate requiring confirmation* and refuses to link | Credibility: we built the brakes, not just the engine |

**Pre-demo checklist:** ASR tested with the presenter's accent and in the venue's noise; synthetic FIRs and injected routes loaded so linkage has something true to find (and this disclosed if asked); lead thresholds tuned so the demo shows 2–3 leads, not 40; suppression path verified; dossier export verified end-to-end with hash chain green; audit view populated; clarification UX rehearsed with a one-tap answer.

---

## 11. Scoring-area coverage matrix

| Judged area | How Copilot addresses it | Evidence |
|---|---|---|
| Test case on the government feed | Vehicle-number query answered live with timestamped, location-wise route | §10 beats 0:00–1:40 |
| Solution presentation | Human-bottleneck narrative, live multilingual demo, honest framing | Deck: problem → 3 shifts → 4 demo beats |
| Architecture & HLD quality | Layered architecture, case graph model, query compiler with guardrails, DDL, API | §§4–8 |
| Maturity of the working platform | Working ASR path, compiler, graph, linkage, dossier, audit — all live | Whole runbook |
| Quality of video analytics output | Quality-gated observations, capability-aware "cannot look" states, calibrated confidences | §6 table, gap honesty |
| Scalability / PoC readiness (~80,000 cameras) | Query-time coverage pruning; graph queries on indexed case graph; edge-first ingest inherited from the foundation | §5.1 pruning; §4.1 L1–L3 |
| Completeness of submission | PPT + HLD + own-feed demo + government-feed demo + output report + optional repo | §17 checklist |
| *Bonus:* hybrid architecture | Edge analytics + central knowledge layers, only metadata centralised | Architecture diagram |
| *Bonus:* cross-camera tracking | Route reconstruction consumed by the Copilot; ReID continuity on non-ANPR cameras | §10 beat 1:40 |
| *Bonus:* edge processing | Edge nodes emit events; alerts at the edge | §5.5 |
| *Bonus:* automated alerts | Case-bound watchlist with audited, explaining alerts | §5.5 |

**Mandatory-model compliance:** Model 1 as the foundation, combined with cross-database correlation, cross-camera search, hybrid edge architecture and automated alerting — within the "Model 1 plus one or more models" rule, and hybrid architecture explicitly permitted.

---

## 12. Validation plan and measured claims

| Metric | Definition | Target |
|---|---|---|
| Time-to-answer | Spoken question → ranked answer card | P95 < 8 s |
| Coverage pruning effectiveness | Share of estate searched vs. estate pruned as impossible | ≥ 95% pruned in urban queries |
| Triage efficiency | Candidate clips presented vs. reviewed to find the true match | ≥ 5× reduction in review minutes |
| Lead precision | Confirmed leads / leads surfaced at q = 0.05 | Report as measured; no flattering rounding |
| Lead recall on injected patterns | Injected repeat-pattern cases recovered | ≥ 0.9 (this is measurable; say so) |
| False-link suppression | Dismissed leads that never re-raise without new evidence | 100% |
| Appearance-link discipline | Share of appearance-only leads presented as standalone | 0% by design |
| Dossier completeness | Required provenance fields present per item | 100% |
| ASR slot accuracy | Correct slots on the evaluation utterance set (3 languages + code-mixed) | ≥ 90% on the test set, per language reported separately |
| Adversarial safety | Attack set (similar plates, look-alike vehicles, spoofed timestamps) rejected or downgraded | 100% rejected or downgraded |

**Harness notes.** Linkage is validated on *synthetic historical case sets with planted patterns* plus a deliberate decoy-pattern set that shares no true link, so false-discovery control is tested rather than asserted. ASR is validated on a recorded utterance set from speakers of Gujarati/Hindi/English/code-mixed Gujarati-English — accents included, because a demo that only understands the presenter is a demo that fails in Rajkot.

---

## 13. Implementation plan (sandbox phase, 4 weeks)

| Week | Deliverable | Done when |
|---|---|---|
| 1 | Consume foundation (registry + observation ledger); case graph schema; synthetic FIR injection | Case graph populated and queryable |
| 1–2 | Ask pipeline: ASR → intent → slots → plan → execution, with transcript and plan display | Worker questions across 6 intents return correct plans |
| 2 | Coverage pruning integrated; ranking model | Urban queries answer in < 8 s over a 7-day window |
| 2–3 | Linkage engine: co-occurrence + co-travel + motif; FDR control; explanation generator | Planted leads found; decoy patterns suppressed |
| 3 | Lead inbox with review workflow, suppression, and audit | Confirm/dismiss recorded; dismissal sticks |
| 3–4 | Dossier composer with hashes, offsets, custody log; eGujCop-shaped write-back payload | A full dossier exports and re-verifies |
| 4 | Adversarial test suite; runbook rehearsal ×2 | Similar-plate and look-alike attacks downgraded; demo runs clean twice |

**Team shape (4–6):** 1 speech/NLP, 1 backend/graph, 1 frontend (timeline + map + inbox), 1 analytics/integration (foundation consumption), 1 governance/validation owner who authors the adversarial suite, 1 presenter-writer. The governance/validation owner is the reason this pitch can survive a jury question about false positives.

---

## 14. Technology stack

| Layer | Choice | Why |
|---|---|---|
| ASR | Multilingual open ASR fine-tuned on Gujarati/Hindi/English police-domain utterances; on-prem inference | Government audio should not leave the state's infrastructure |
| Intent/slots | Small fine-tuned classifier + constrained extractor | Deterministic, auditable, cheap; no free-text-to-SQL |
| Query execution | PostgreSQL/PostGIS + pgvector; compiled plans stored and re-runnable | Reproducibility is a legal requirement, not a nicety |
| Case graph | Same database, indexed adjacency tables (documented above) | Avoid a graph database whose operational cost buys little here |
| Linkage stats | scipy/statsmodels-level stack with BH-FDR; nightly batch + incremental updates | Standard, explainable, reviewable statistics |
| Dossier | Server-side PDF/HTML with SHA-256 manifests | Court artefact, not a screenshot |
| Integration | eGujCop/CCTNS read path; VAHAN/SARTHI lookups for enrichment | As the programme specifies |
| Deployment | On-prem bundle per data centre, offline-capable | Government IT reality; no forced cloud tenancy |

---

## 15. Risks and honest limitations

| Risk | Impact | Mitigation |
|---|---|---|
| Linkage false positives | Reputational and human harm | FDR control, minimum-evidence thresholds, explanation + "what we are NOT saying", mandatory human review, dismissal memory |
| Data quality of FIR/case metadata | Bad graph → bad leads | Validate case ingestion; show data-quality warnings to the officer instead of silent failure |
| Language coverage | Officers abandon the tool | Three-language + code-mixed support from day one; transcript always editable; no voice = typing always available |
| Over-reliance on scores | Investigative tunnel vision | Reasoning shown before score; wording discipline; training material ships with the product |
| Privacy objections to case linkage | Deployment stall | Case-scoped by construction, audit-visible, oversight export; no person-level linkage in v1 |
| Foundation analytics underperform | Copilot's value shrinks | §6 degradation matrix; capability-aware "we could not look" states |
| ASR in noisy stations | Friction on real shifts | Editable transcript; typed fallback; intent-level (not word-perfect) robustness |

**Limitations stated plainly:** Copilot cannot find what no camera saw; it cannot convert a low-quality read into evidence; it cannot decide guilt, and it must never be allowed to try. It narrows review from hours to minutes and turns patterns into reviewable leads. That is the entire claim.

---

## 16. Beyond the hackathon

**Pilot design.** Two districts, 60 investigating officers, 90 days. Primary endpoint: *investigator-hours per case with CCTV component*, measured against a control group. Secondary: dossier acceptance rate by prosecutors, lead confirmation rate, alert fatigue index (alerts per officer per shift vs. actioned share).

**Adoption path.** Start as a *read-only companion* to existing practice — no change to standing orders, no new powers — then formalise watchlist and dossier flows with Home Department circulars. Systems that demand organisational change before proving value die in procurement.

**Productisation.** Copilot is the natural upsell above any VMS integration: hardware becomes commodity, and the durable value sits in the case graph. Long-run, the case graph is the state's institutional memory of criminal patterns — which makes governance (§9) not a cost centre but the licence to operate.

---

## 17. Submission checklist

| Required item | Source in this document |
|---|---|
| Solution presentation (PPT/PDF) | §§1, 3, 4.3, 5.3, 9, 10, 11, 16 condensed to ~12 slides |
| Technical proposal / HLD | §§4–8, 13–14 |
| 2–3 minute demo on own feed | §10 runbook on your own recorded/simulated feeds |
| Demo on government feed + output report | §10 live on the sandbox feeds + §12 metrics report |
| Optional hosted URL / repo | Deploy the console; README with one-command bring-up and the adversarial test suite runnable |
| Eligibility documents | Category 1: student/institution proof or DPIIT recognition; Category 2: incorporation documents — confirm current requirement on the portal |

---

## 18. Glossary

| Term | Meaning |
|---|---|
| Case graph | Graph of cases, vehicles, observations, locations and the links between them |
| Co-travel | Two vehicles repeatedly moving together across camera sequences |
| Dossier | Case-ready, provenance-complete evidence bundle with hashes and custody log |
| FDR / Benjamini–Hochberg | Statistical procedure controlling the expected share of false discoveries among surfaced leads |
| Lift / surprise | Observed co-occurrence over expected, and its negative log Poisson probability |
| Motif | Recurring ordered camera/time/class pattern matching a known modus operandi |
| Plan (query plan) | Stored, typed, re-runnable representation of an investigator's question |
| ReID | Re-identification embedding, used here only as weak supporting evidence |
| Slot filling | Converting speech/text into a fixed schema of time, place, vehicle, person, case |
| Write-back | Creating the dossier inside the case record system rather than as an attachment |

## Appendix A — Three runner-up ideas considered, and why they lost

**A1. Sentinel Trust — the network that watches itself.** Continuous audit of each camera's integrity and real capability: tamper, defocus, displacement, drift, dead feed; realised-coverage truth per road segment; predictive maintenance tickets; and a one-second answer to *"was camera X working at time T?"* — the question defence counsel asks. Strong, genuinely novel, cheap to demo (a moved or spray-painted camera raising an alert is memorable). It lost as a *headline* pitch only because the judged test is vehicle-route tracking, and a trust layer must borrow a tracking answer anyway. It is the best **module** in this whole set: fold it into either main pitch as the "observe" layer of the coverage graph, where tamper and health events directly modify per-camera detectability.

**A2. Coverage planner — where the next 500 cameras go.** Optimise new installations by marginal realised coverage per rupee, weighted by crime hotspots and incident history: a pure decision-support tool that spends public money better and needs no new data collection. Very persuasive to a police leadership jury, trivially demoed (a before/after coverage heatmap), and it has an honest business case. It lost because it answers a *planning* question rather than the programme's *operational* test, and because it depends on the registry that the other ideas build. Best positioned as the "phase 2 module" slide of either main document.

**A3. Consent-based private camera onboarding marketplace.** Given the direction of expanding CCTV with public and institutional participation, build the onboarding and consent layer: a shopkeeper or housing society registers a camera, grants scoped access (metadata-only by default), receives a receipt, and can revoke — with an audit trail showing exactly what was queried. Solves the political blocker rather than the technical one, and it is the only idea here that *increases* coverage without public spending. It lost because it is a workflow and policy product with a thin technical demo for a technical jury. Best kept as the roadmap slide about how the estate grows beyond government cameras.

## Appendix B — Choosing between Document 1 and Document 2

| Dimension | 1 — Coverage-Graph Route Reconstruction | 2 — Sentinel Copilot |
|---|---|---|
| Primary axis | Sensor network and inference under uncertainty | Investigator workflow and case intelligence |
| Strongest judge appeal | Technical jury, HLD and scalability criteria | Police leadership jury, adoption and outcomes |
| Day-test answer | Direct: route with observed/inferred badges and gaps | Direct, wrapped in a natural-language ask and a case dossier |
| Novelty risk | Medium — closest analogue is a tracking system done properly | High — the linkage engine has no analogue in this market |
| Build risk | Higher: geometry, calibration, clock alignment are unglamorous work | Lower: mostly data and product engineering over a foundation |
| Dependency on strong analytics | High (read rates drive everything) | Medium (degrades into attribute search, still useful) |
| Best use of a 6-member team | If you have GIS + CV depth | If you have backend/product depth and a strong presenter |
| Governance story | Strong (uncertainty, evidence integrity) | Strongest (statistical control, human-in-the-loop, anti-automation-bias) |

**Recommendation.** If the team's deepest skills are computer vision and geospatial engineering, lead with Document 1 and borrow Document 2's linkage engine as a bonus module. If the team's deepest skills are backend, data and product — and the presenter is strong — lead with Document 2, because it competes on a criterion that no competing team will even think about, and it demos in a way police leadership recognises immediately. Either way, implement the same Model 1 coverage graph underneath: it is the mandatory component, and it is the foundation both documents assume.
