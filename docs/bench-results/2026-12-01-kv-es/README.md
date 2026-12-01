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
- **D3 — gepaartes Block-Bootstrap** für `ΔES = ES(A) − ES(B)`: Blöcke von 4096 aufeinanderfolgenden
  Positionen je Segment (bei `v1` 1000 = ein ganzes Segment), mit Zurücklegen 2.000-mal resampelt,
  Seed 20261201, Perzentil-95 %-Intervall. Dieselbe Konstruktion wie `tools/kv_k1.py` und der A/B
  vom 25.11. (32 × 4096).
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

## 7. Ergebnisse (nach dem Lauf)

*(folgt; Abschnitte 1–6 waren vor dem Rechnen fest)*

## 8. Grenzen

*(folgt mit §7)*

## Dateien

- `README.md`: diese Vorregistrierung und das Ergebnis.
- `inventories.json`: die vier Inventare (Ordner, Anker, Arme, Paare, Blocklänge).
- `../../../tools/kv_es.py`: das Werkzeug (ES, Block-Bootstrap, Rangfolgen).
- `../../../terminal/tools/quant_quality.py`: trägt jetzt `expected_shortfall()` und den
  opt-in-Subcommand `es`; die bisherigen Subcommands und ihre Ausgaben sind unverändert.
- Rohausdruck: `Strata-data/bench/kv-es-live-2026-12-01.json` (außerhalb Git).
