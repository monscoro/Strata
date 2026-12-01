# Befund: Die Zentrierung senkt die Schwere der eigenen Extremfehler nicht (01.12.2026)

**Kurzfassung.** Misst man die Tail-Schwere so, wie es die ES-Anregung verlangt — **jeder Arm
definiert seinen eigenen Tail** (marginales ES99/ES99.9), dann zeigt die Mittelwert-Kalibrierung
(`STRATA_KV_CENTER`, „C") **keinen** Tail-Gewinn. Der bisher berichtete „Tail-Gewinn" von −2,32 nats
war ein **Auswahl-Effekt** des bedingten Tail-Mittels, das die Positionen nach der KL *ohne* C
auswählt. Auf dem zweiten 128K-Text ist ES99 unter C sogar signifikant **schlechter**
(+0,3231 nats, 95 % [+0,0301, +0,5789]). Das Fenster (`q4u32w`) bestätigt sich dagegen auch in der
Schwere.

## Messung

- **Definition:** empirisches Expected Shortfall mit anteiliger Gewichtung an der Quantilgrenze,
  `ES_α = (1/(1−α))·∫_α^1 F⁻¹(u) du`; ES99 = schlechteste 1 %, ES99.9 = schlechteste 0,1 %,
  **eigener Tail je Arm** (marginal). Kein neuer GPU-Lauf; TSVs, die schon auf der Platte lagen.
- **Daten:** `t1` (cwe-128k, 131.060 Positionen), `t2` (cwe-128k, 131.055), `v1` (natürlicher Text,
  4.995). KL top-64 gegen fp16, wie in den veröffentlichten Paaren.
- **Intervall:** gepaarter **Non-overlapping** Block-Bootstrap (feste, nicht überlappende Blöcke:
  4096er-Blöcke, bei `v1` 1000 = Segment; 2.000 Resamples, Seed 20261201, Perzentil 95 %). Kein
  Moving-Block-Bootstrap — die Blöcke sind disjunkt.
- **Vor dem Lauf festgelegt:** Definitionen, Fragen und Annahmeregeln in
  `docs/bench-results/2026-12-01-kv-es/` (§§1–6, Commit `32c323d0a`).

| Paar (A − B) | bedingtes Tail-Mittel (1 %, nach KL_B) | ΔES99 (eigener Tail) | ΔES99.9 (eigener Tail) |
|---|---:|---:|---:|
| t1 Fenster − Grid | −2,7198 | **−0,5312 [−0,7658, −0,2722]** | **−0,5311 [−0,9479, −0,1345]** |
| t2 Fenster − Grid | −3,3520 | **−1,2409 [−1,5041, −0,9454]** | **−1,0610 [−1,5780, −0,5865]** |
| v1 Fenster − Grid | −0,9274 | **−0,6810 [−0,9715, −0,1662]** | **−1,0814 [−2,3320, −0,4811]** |
| t1 C − noc | −2,3223 | −0,0093 [−0,2869, +0,2688] | −0,1226 [−0,5394, +0,2930] |
| t2 C − w | −2,2398 | **+0,3231 [+0,0301, +0,5789]** | −0,0217 [−0,4037, +0,3889] |
| v1 C − w | −0,3407 | +0,0888 [−0,0083, +0,4265] | +1,1995 [+0,0645, +3,7208] (fünf Blöcke, Hinweis) |

Positive Werte = A ist schlechter. Fett = Intervall schließt 0 aus. Die `v1`-Zeile ruht auf **fünf**
Resampling-Einheiten (einem Block je Segment) und ist deshalb **kein Test**, sondern ein Hinweis; das
Replikationsprotokoll hatte den Block-Bootstrap bei `v1` bewusst nicht eingesetzt
(`2026-11-29-q4u32w-replication/README.md` §2). Keine Aussage dieses Befundes stützt sich auf sie.

## Warum das Survey §15 bestätigt und nicht widerlegt

Das **bedingte** Tail-Mittel wählt die Positionen nach der KL des Vergleichsarms aus. Positionen, die
dort zufällig hoch liegen, fallen im anderen Arm zur Mitte zurück — ein Teil des „Gewinns" entsteht
durch die Auswahl selbst. Survey §15 hatte das für das 128K-C-Paar nachgerechnet (ρ = 0,5678,
Varianzverhältnis 0,9902; vorhergesagt 3,1497, gemessen 3,1723). Die neue Messung zeigt die Folge
direkt: Bei jedem Zentrierungs-Paar ist der bedingte „Gewinn" groß (−0,34 bis −2,32 nats), das
marginale ES aber flach oder positiv. Selbst beim **Fenster**, wo der Effekt real ist, übertreibt das
bedingte Tail-Mittel um das Zwei- bis Fünffache (−2,72 gegen −0,53; −3,35 gegen −1,24).

## Was daraus folgt

- **Das bedingte Tail-Mittel steuert nicht mehr.** Steuerungssignal ist das **marginale ES99/ES99.9**
  (eigener Tail je Arm). Das ist die einzige Übernahme aus der ES-Anregung, und sie korrigiert
  unseren bisherigen Tail-Befund.
- **Das Tor bleibt das gepaarte Mittel** (S2, G1-validiert). ES99 ist in allen vier Inventaren
  **ranggleich zu mean** (Kendall τ = +1,000) und als Entscheidungskriterium redundant — dasselbe
  Ergebnis wie G1 mit ρ = 0,982. ES hat außerdem **keine** zertifizierte Kalibrierung am bekannten
  Verlust (die G1-Roh-TSVs sind weg; als „nicht gelaufen" dokumentiert).
- **ES99.9** ist eine brauchbare Extrem-Schwerezahl bei 128K (131 Positionen im Tail, Auflösung ab
  ~0,5 nats), bei 5.000 Positionen (4 im Tail) nicht.
- **Die Zentrierung bleibt draußen** — unter der ES-Hierarchie erst recht. Die Formatentscheidung
  des PRs ist davon nicht betroffen.

## Was nicht behauptet wird

Keine neuen Läufe; kein zertifizierter Verlusttest für ES; ein Modell, eine Karte; nur
Rangaussagen **innerhalb** eines Inventars; Bootstrap ohne Korrektur über 18 Vergleiche. Gemessen
ist die Schwere der **KL-Abweichung gegen fp16**, nicht die Schwere von Endfehlern in einer Aufgabe.
Der Bootstrap ist ein **Non-overlapping** Block Bootstrap (feste, nicht überlappende Blöcke); die
`v1`-Intervalle beruhen auf fünf Blöcken und sind Andeutung, nicht Test.

## Reproduktion

- Regeln und Ergebnis: `docs/bench-results/2026-12-01-kv-es/README.md`, `inventories.json`
- Werkzeug: `tools/kv_es.py`; opt-in `es`-Subcommand in `terminal/tools/quant_quality.py`
- Rohausdruck: `Strata-data/bench/kv-es-live-2026-12-01.txt` / `.json` (außerhalb Git)
