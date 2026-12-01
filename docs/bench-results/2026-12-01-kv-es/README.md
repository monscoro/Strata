# Expected Shortfall (ES99, ES99.9) für die KV-Steuerung: vorregistrierte Prüfung auf vorhandenen Läufen (01.12.2026)

## 1. Der Vorschlag (externe Anregung)

Eine Anregung aus dem Team schlägt vor, unsere Qualitätsbewertung um zwei Kennzahlen zu erweitern:
**ES99** (mittlere KL der schlechtesten 1 % der Positionen) und **ES99.9** (mittlere KL der
schlechtesten 0,1 %). Beides ist das **Expected Shortfall** (auch Conditional Value-at-Risk, CVaR)
aus der Risikomathematik. Im Gegensatz zum Quantil p99, das nur die *Eintrittsschwelle* eines
Risikobereichs beschreibt, misst ES die *durchschnittliche Schwere* darüber.

Vorgeschlagene Hierarchie:

| Messgröße | Funktion |
|---|---|
| **ES99** | primäre Optimierungs- und Steuergröße |
| **ES99.9** | Bewertung besonders schwerer Extremfehler |
| KL-p99 | sekundäre Vergleichsgröße |
| Mean-KL | Schutzkriterium gegen allgemeine Qualitätsverluste |
| Block-MSE | technische Diagnosegröße |

Gefordert: jeder Codec-Arm definiert seinen **eigenen Tail**, die exakte empirische ES-Definition
mit anteiliger Gewichtung an der Quantilgrenze, gepaarte Block-Bootstrap-Konfidenzintervalle,
rückwirkend auf alle vorhandenen Messreihen **ohne neue GPU-Läufe**. Leitfrage: ändert sich die
Rangfolge der Varianten, und müssen verworfene Ansätze neu bewertet werden?

Literaturangaben der Anregung (beide **extern**, Existenz geprüft, Inhalt nicht von uns gelesen):
Rockafellar & Uryasev (2000), *Optimization of Conditional Value-at-Risk*, Journal of Risk 2(3),
21–41; Acerbi & Tasche (2002), *On the Coherence of Expected Shortfall*, Journal of Banking &
Finance 26(7), 1487–1503, DOI 10.1016/S0378-4266(02)00283-2.

Der Kern-Satz der Anregung — „nicht die Rekonstruktionsgenauigkeit des KV-Caches optimieren,
sondern die Schwere der tatsächlich entstehenden Modellfehler minimieren" — ist genau die Frage,
die unsere Tail-Befunde aufgeworfen haben (Schlechteste 1 % tragen 79 % der mittleren KL,
Survey §15).

## 2. Was dazu schon im Baum steht

ES99 ist für uns **nicht neu**: als `cvar99` steht es in `tools/kv_g1.py` und `tools/kv_tail.py`,
und G1 hat es geprüft. Zwei Ergebnisse, die in **entgegengesetzte** Richtungen zeigen:

- `cvar99` **sieht** den zertifizierten Sink-Verlust, den p99 nicht sieht (`2026-10-28-g1-features/`,
  Kopfzeilen von `tools/kv_tail.py`). Das stützt die Anregung.
- `cvar99` ist als Ranginstrument **redundant** (ρ = 0,982 gegen mean) und **scheitert an der
  G1-Leiter** (`2026-10-28-g1-features/`). Das begrenzt, was ES99 als Steuergröße leisten kann.

Neu am Vorschlag ist deshalb nicht ES99 selbst, sondern **ES99.9** (der tiefere Tail), die exakte
Definition mit Grenzgewichtung, der eigene Tail je Arm und die gepaarten Bootstrap-Intervalle.

Ein zweiter Punkt aus unserem Baum: das **bedingte** Tail-Mittel (Tail nach KL_B ausgewählt) ist
regressionsanfällig (Survey §15, mit unseren Zahlen nachgerechnet). Ein **marginales** ES, bei dem
jeder Arm seinen eigenen Tail definiert, hat diesen Auswahl-Effekt *nicht*. Das ist ein echter
Vorteil des Vorschlags und wird unten mitgeprüft (Q4).

## 3. Definitionen (fest vor dem Rechnen)

- **D1 — ES:** `ES_α = (1/(1−α)) · ∫_α^1 F⁻¹(u) du`. Empirisch mit anteiliger Gewichtung an der
  Quantilgrenze: bei `m = (1−α)·n` geordneten Verlusten zählen die `floor(m)` größten voll, der
  nächste mit dem Rest `m − floor(m)`; geteilt durch `m`. ES99 = mittlere KL der schlechtesten 1 %,
  ES99.9 = der schlechtesten 0,1 %.
- **D2 — eigener Tail je Arm** (marginal, wie gefordert). KL-Support **top-64** (die veröffentlichte
  Definition; die TSVs tragen 64 Nachbarn). Die alten G1-Zahlen standen auf kl256 und sind
  niveaumäßig nicht vergleichbar.
- **D3 — gepaartes Non-overlapping Block-Bootstrap** für `ΔES = ES(A) − ES(B)`: **feste,
  nicht überlappende** Blöcke von 4096 aufeinanderfolgenden Positionen je Segment (bei `v1` 1000 =
  ein ganzes Segment), mit Zurücklegen 2.000-mal resampelt, Seed 20261201, Perzentil-95 %-Intervall.
  Das ist **kein** Moving-Block-Bootstrap: die Blöcke sind disjunkt, es gibt keine überlappenden
  Fenster. Dieselbe Konstruktion wie im A/B vom 25.11. (32 × 4096, 10.000 Resamples, Seed 20261125).
- **D4 — p99 bleibt nearest-rank** (wie `tools/kv_criterion.py`). Wo in den Protokollen
  `np.quantile`-Zahlen stehen, bleiben sie als solche gekennzeichnet (der Unterschied ist klein,
  dokumentiert in der Replikation §9).
- **D5 — Tail-Anzahl:** ES99.9 ist nur eine Zahl, wenn `n ≥ 1000`; die Anzahl Positionen im Tail
  wird bei jeder Zahl mitberichtet.

## 4. Fragen (fest vor dem Rechnen)

- **Q1 Rangfolge:** ordnen ES99 und ES99.9 die Arme anders als mean KL und als p99? (Tabelle je
  Inventar, Kendall τ zwischen den Kennzahlen.)
- **Q2 Zusatzinformation:** ordnet ES99.9 anders als ES99, oder ist es nur ES99 in größer?
- **Q3 Schwere:** auf den Zentrierungs-Paaren (`t1` noc/c/tslice, `t2` c/w), wo p99 in die falsche
  Richtung zeigt, zeigen ES99 und ES99.9 den Tail-Gewinn — mit gepaartem Intervall?
- **Q4 Auswahl-Effekt:** marginales ΔES gegen das bedingte Tail-Mittel (Tail nach KL_B ausgewählt).
  Zeigen beide in dieselbe Richtung, oder gewinnt nur das bedingte Tail?
- **Q5 Auflösung:** Bootstrap-Intervallbreite von ES99.9 bei 128K gegen `v1`; ab wie vielen
  Positionen ist ES99.9 überhaupt steuerbar?
- **Q6 Entscheidungs-Flip:** die vorgeschlagene Hierarchie angewandt auf unsere dokumentierten
  Paare — kippt eine der festgehaltenen Entscheidungen (Fenster genommen, Zentrierung verworfen,
  S verworfen, S2 bestanden)?

## 5. Entscheidungsregeln (fest vor dem Rechnen)

- **A1 — ES99.9 als Schwere-Kennzahl:** angenommen, wenn auf mindestens einem Zentrierungs-Paar
  ES99.9 fällt, während p99 steigt, **und** das gepaarte Intervall von ΔES99.9 ganz unter 0 liegt.
- **A2 — ES als Steuergröße:** nur, wenn ES99 oder ES99.9 mindestens eine Rangfolge *anders* als
  mean liefert **und** diese Ordnung von einem unabhängigen Endpunkt gestützt wird (Top-1/McNemar,
  wo aufgezeichnet). Ist die Rangfolge identisch zu mean, ist ES99 redundant (wie G1) und bleibt
  Diagnosegröße, keine Steuergröße.
- **A3 — ES99.9 nur wo auflösbar:** ES99.9 darf nur steuern, wo sein Intervall die Effekte
  auflöst, die wir steuern; die kleinste brauchbare `n` wird benannt.
- **A4 — welche Zahl das Steuer übernehmen darf:** gewinnt nur das **bedingte** Tail-Mittel, nicht
  aber das marginale ES, dann gilt der Auswahl-Effekt (Survey §15) und die betreffende Zahl bleibt
  beschreibend. Umgekehrt darf ein marginales ES mit klarem Intervall steuern, auch wenn das
  bedingte Tail-Mittel verzerrt ist.
- **A5 — nichts am Bestehenden:** dieser Lauf ändert keinen Default, keinen PR-Inhalt und kein
  vorregistriertes Tor. S2 und T1/T2/H1–H5 bleiben unangetastet.

## 6. Was nicht läuft

- **Keine neuen GPU-Läufe.** Alles rückwirkend aus den vorhandenen TSVs.
- Die eingefrorenen G1-Kalibrierungspaare haben keine Roh-TSVs mehr (Survey §13): die Prüfung
  „muss einen zertifizierten Verlust ablehnen" **läuft für ES nicht**. ES hat damit *keine*
  zertifizierte Endpunkt-Kalibrierung, mean KL hat eine (G1). Das begrenzt, was diese Auswertung
  entscheiden kann — und wird im Ergebnis so hingeschrieben.
- Die alten G1-Läufe auf kl256 sind weg; gerechnet wird auf top-64 wie bei den Live-Paaren.

## 7. Ergebnisse (01.12.2026, aus den TSVs von `t1`, `t2`, `v1`)

Kanonische Kurzfassung des Befunds: `docs/research/KV_TAIL_SEVERITY_FINDING.md`.

Alle Zahlen aus `tools/kv_es.py` (Rohausdruck `Strata-data/bench/kv-es-live-2026-12-01.txt` und
`kv-es-live-2026-12-01.json`, außerhalb Git). KL top-64 gegen fp16, eigener Tail je Arm, Intervalle
aus dem gepaarten **Non-overlapping** Block-Bootstrap (D3).

| Inventar | Arm | mean KL | p99 | ES99 (n) | ES99.9 (n) |
|---|---|---:|---:|---:|---:|
| t1 Fenster | `q4u32` | 0,078700 | 2,3570 | 6,0268 (1310) | 11,7087 (131) |
| | `q4u32w` | 0,069493 | 1,9837 | 5,4956 (1310) | 11,1776 (131) |
| t1 Zentrierung | `q4u32w-noc` | 0,069493 | 1,9837 | 5,4956 (1310) | 11,1776 (131) |
| | `q4u32w-c` | 0,069453 | 2,0186 | 5,4864 (1310) | 11,0551 (131) |
| | `q4u32w-tslice` | 0,069982 | 1,9940 | 5,5399 (1310) | 11,1377 (131) |
| t2 128K | `q4u32` | 0,096831 | 2,9404 | 7,2101 (1310) | 14,1232 (131) |
| | `q4u32w` | 0,080271 | 2,4140 | 5,9692 (1310) | 13,0622 (131) |
| | `q4u32w-c` | 0,083820 | 2,5538 | 6,2923 (1310) | 13,0405 (131) |
| | `q4u32w-cv1` | 0,085362 | 2,5982 | 6,3734 (1310) | 13,1783 (131) |
| v1 natürlicher Text | `q4u32` | 0,045738 | 0,6336 | 1,7513 (49) | 5,1299 (4) |
| | `q4u32w` | 0,025383 | 0,3498 | 1,0703 (49) | 4,0485 (4) |
| | `q4u32w-c` | 0,025409 | 0,3414 | 1,1591 (49) | 5,2480 (4) |
| | `q4u32w-cv1` | 0,021861 | 0,2980 | 0,7705 (49) | 2,2731 (4) |

**Q1 — Rangfolge.** ES99 ordnet in **allen vier** Inventaren genauso wie mean KL (Kendall
τ = +1,000). p99 weicht in zwei von vier ab (t1 Zentrierung τ = −0,333, v1 τ = +0,667), ES99.9 in
drei von vier (τ = +0,333 / +0,667 / +0,667). Der Unterschied „Tail sehen" ist also real — aber er
liegt bei p99 und ES99.9, nicht bei ES99 gegen mean.

**Q2 — bringt ES99.9 eigene Information?** Ja, es ordnet um (τ(ES99, ES99.9) = 1,000 / 0,333 /
0,667 / 0,667) — aber jede dieser Umsortierungen liegt im Rauschen oder zeigt „schlechter":
`t2` c gegen w −0,0217 [−0,4037, +0,3889], `t1` tslice gegen noc −0,0399 [−0,4141, +0,3175],
`v1` c gegen w **+1,1995 [+0,0645, +3,7208]** (im Intervall *schlechter*; dieses Intervall beruht auf
nur fünf Blöcken und ist ein Hinweis, kein Test — siehe unten). Auflösend ist ES99.9 nur, wo es
„schlechter" sagt.

**Q3 — Schwere bei den Zentrierungs-Paaren (A1).** **Nicht erfüllt.** Marginales ES zeigt keinen
Tail-Gewinn der Zentrierung: `t1` c gegen noc ΔES99 −0,0093 [−0,2869, +0,2688], ΔES99.9 −0,1226
[−0,5394, +0,2930] (beide flach), während p99 in die falsche Richtung zeigt (1,9837 → 2,0186).
Auf `t2` ist ES99 **+0,3231 [+0,0301, +0,5789]**, also signifikant *schlechter*. Die 2,32 nats
„Tail-Gewinn" aus dem bedingten Tail-Mittel sind **marginal nicht vorhanden**: die Schwere der
eigenen Extremfehler wird nicht kleiner.

**Q4 — Auswahl-Effekt (A4).** Das bedingte Tail-Mittel zeigt überall große „Gewinne": −2,3223 /
−2,2510 (`t1`), −2,2398 / −2,2909 (`t2`), −0,3407 / −0,5388 (`v1`), während das marginale ES bei
denselben Paaren flach oder positiv ist. Selbst beim Fenster übertreibt es: −2,7198 gegen
marginales ΔES99 −0,5312, −3,3520 gegen −1,2409. Das bedingte Tail-Mittel verzerrt also **in
beide Richtungen** und darf nicht steuern; das marginale ES ist die ehrliche Zahl. Damit ist die
Regressions-Erklärung aus Survey §15 nicht nur nachgerechnet, sondern mit der vorgeschlagenen
Definition (eigener Tail je Arm) **gemessen**.

**Q5 — Auflösung (A3).** Bei 128K (131 Positionen im ES99.9-Tail) sind die Intervalle halbseitig
~0,2–0,5 nats breit: ES99.9 löst Effekte ab ~0,5 nats auf. Bei `v1` (4 Positionen im Tail) sind sie
1,2–2,0 nats breit; ES99.9 ist dort nicht steuerbar, ES99 (49 Positionen) nur für große Effekte.

**Vorsatz zu `v1` (fünf Blöcke).** Das Replikationsprotokoll hat den Block-Bootstrap bei `v1`
bewusst **nicht** eingesetzt, weil 5.000 Positionen zu wenige Blöcke ergaben
(`2026-11-29-q4u32w-replication/README.md` §2). Der ES-Lauf setzt ihn dort trotzdem ein — mit
**fünf** Blöcken (einem je Segment). Fünf Resampling-Einheiten ergeben eine sehr grobe
Perzentil-Intervalschätzung (5⁵ = 3.125 mögliche Blockmultisets); die `v1`-Intervalle sind deshalb
**nur Andeutungen, keine Tests**. Keine Entscheidung in §5 stützt sich auf sie: A1 scheitert an
`t1`/`t2` (32 Blöcke), A2 stützt sich auf die Rangfolgen (punktweise, ohne Bootstrap), A3 verlangt
128K-Auflösung.

**Q6 — kippt eine Entscheidung (A2/A5)?** **Keine.** Fenster gegen Grid: bestätigt, auch in der
Schwere (ΔES99 −0,5312 [−0,7658, −0,2722] auf `t1`, −1,2409 [−1,5041, −0,9454] auf `t2`, je 32 Blöcke;
auf `v1` −0,6810 [−0,9715, −0,1662] bei fünf Blöcken, also Andeutung). Zentrierung: bleibt draußen —
unter der vorgeschlagenen Hierarchie erst recht, weil die Schwere marginal nicht sinkt. `v1` passende
Tabelle: ΔES99 −0,2998 [−0,6549, +0,0140], ΔES99.9 −1,7754 [−3,1709, +0,2432], nicht auflösbar — wie
zuvor. S verworfen, S2 bestanden: unverändert.

**Verdict nach §5:** ES99 ist als Steuergröße **abgelehnt** (A2: ranggleich zu mean, also redundant,
wie schon G1 mit ρ = 0,982 gefunden hat) und bleibt **Schwere-/Diagnosezahl**. ES99.9 ist **keine**
Steuergröße (A1 nicht erfüllt, A3 nur ab 128K) und bleibt Extrem-Schwere-Bericht mit beigefügter
Tail-Anzahl. Übernommen wird dagegen, was A4 festgelegt hat: **das bedingte Tail-Mittel wird als
Steuerungssignal durch das marginale ES99/ES99.9 ersetzt** (das ändert S2 nicht am Tor, nur am
Signal; eingetragen in Survey §13). p99 bleibt wie im Vorschlag sekundär. Mean KL bleibt Tor: es
ist die einzige Kennzahl mit zertifizierter Endpunkt-Kalibrierung (G1).

## 8. Grenzen

- **Keine ES-Kalibrierung am zertifizierten Verlust.** Die G1-Roh-TSVs sind weg (Survey §13), die
  Leiter „muss einen bekannten Verlust ablehnen" läuft für ES **nicht**. ES hat damit weniger
  ausgewiesene Validierung als mean; wo die beiden sich nicht widersprechen (sie tun es nirgends),
  gewinnt deshalb mean.
- Ein Anker (fp16) je Inventar, KL top-64 (mehr tragen die TSVs nicht), ein Modell, eine Karte.
- Bootstrap-Intervalle ohne Korrektur über 18 Vergleiche; Blöcke als unabhängig behandelt (32 bei
  128K, 5 bei `v1`). Die Aussagen zu Rangfolgen gelten nur **innerhalb** eines Inventars.
- **Terminologie:** das Verfahren heißt Non-overlapping Block Bootstrap (feste, nicht überlappende
  Blöcke). Ältere Notizen im Baum nennen dieselbe Konstruktion „Moving-Block-Bootstrap"
  (`tools/kv_k1.py`, `docs/bench-results/2026-11-03-*/`, `2026-11-10-merge-reeval/`) — die
  Intervalle dort sind dieselben, nur der Name war falsch. Die Historie wird nicht umgeschrieben;
  die Korrektur steht hier.
- ES99.9 hat bei `v1` 4 Positionen im Tail; jede Zahl dort steht und fällt mit einzelnen
  Positionen.
- Gemessen ist die Schwere der **KL-Abweichung gegen fp16**, nicht die Schwere von Endfehlern in
  einer Aufgabe. Der Satz der Anregung („die Schwere der tatsächlich entstehenden Modellfehler
  minimieren") ist damit nur indirekt geprüft.


## Dateien

- `README.md`: diese Vorregistrierung und das Ergebnis.
- `inventories.json`: die vier Inventare (Ordner, Anker, Arme, Paare, Blocklänge).
- `../../../tools/kv_es.py`: das Werkzeug (ES, Non-overlapping Block-Bootstrap, Rangfolgen).
- `../../../terminal/tools/quant_quality.py`: trägt jetzt `expected_shortfall()` und den
  opt-in-Subcommand `es`; die bisherigen Subcommands und ihre Ausgaben sind unverändert.
- Rohausdruck: `Strata-data/bench/kv-es-live-2026-12-01.json` (außerhalb Git).
