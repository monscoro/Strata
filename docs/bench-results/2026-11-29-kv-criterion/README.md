# KV-Entscheidungskriterium S: Tail gewinnen, Masse halten (vorregistriert, 2026-11-29)

**Status: Regel S wurde vor der Auswertung fixiert (§0–§5, unverändert) und ist in §6 verworfen
worden.** Die Revision S2 in §6 ist post hoc und **nicht als Tor übernommen**. Die Auswertung ist
offline (Existenzdaten, kein GPU), die Paarliste steht in `pairs.json`. Bis zur Validierung an einem
unbenutzten Prüfling gelten die bestehenden Protokolle (T1/T2, H1–H5), nicht S2.

## 0. Warum ein Kriterium und welche Frage

Daves Antwort auf unsere MSE-gegen-KL-Mail (dieser Baum: `docs/research/KV_MEAN_CALIBRATION_SURVEY.md`
§12) empfiehlt als primären Endpunkt KL-p99 oder p99.9, als sekundär das Tail-Mittel und ergänzend
Top-1/McNemar. Das ist als Hinweis willkommen, aber für unseren Baum nicht direkt übernehmbar:

- Unser G1 (`2026-10-28-g1-features/README.md`) hat **p99 an der Prüfregel scheitern** lassen: es sieht
  den einen zertifizierten Verlust nicht (`+0,07562`, Intervall berührt die 0) und meldet auf der
  letzten Leiterstufe einen Unterschied, wo Gleichstand verlangt ist. `cvar99` sieht den Verlust,
  ist aber als Ranginstrument redundant (ρ = 0,982 gegen Mean KL).
- Dasselbe G1 hat `flip` am Paritätspaar und `flip_m1` am zertifizierten Verlust scheitern lassen.
  Top-1 ist also als *Diagnose* brauchbar, aber nicht als gekalibrierter Endpunkt.
- Unsere eigene Zentrierung hat gezeigt, dass Tail und Masse gegenläufig sein können: schlechteste
  1 % −2,32 nats, übrige 99 % +0,023 nats, p99 **schlechter**, Mittel flach. Ein einzelner Wert
  (Mean, p99 oder MSE) hätte diesen Hebel falsch bewertet.

Die Frage an das Kriterium ist deshalb nicht „welche Zahl ist am größten", sondern: **gewinnen wir
im Tail, ohne die Masse zu bezahlen — und ist das mit unseren bekannten Paaren vereinbar?**

## 1. Daten und Aggregation

- Paar `(A, B, fp16)`: Kandidat A gegen Baseline B, beide teacher-forced, gleiche Positionen,
  derselbe Anker fp16. Alle Größen sind **gepaarte Differenzen `A − B`**.
- KL über die Obergrenze `topk` der Referenz, mit Floor-Substitution wie in `qq.kl_between`. Der
  Support (`64` oder `256`) wird immer mit dem Wert mitgeliefert.
- Einheit der Unsicherheit ist bei den Kalibrierungspaaren das **Segment** (n = 8, t mit df = 7,
  `t_{.975,7} = 2,365`, einseitig `t_{.95,7} = 1,895`); bei 128K-Läufen mit einem Segment die
  **Position** (gepaarter t-Test, n = 131.060). Die fünf v1-Segmente (n = 5) laufen mit
  Normalnäherung (`1,960` / `1,645`) und werden im Ausdruck als solche gekennzeichnet. Segment-
  und Positionsergebnisse werden nie vermischt.
- Anker und einseitige Auflösung bei echter Parität stehen bei **jeder** Zahl dabei (M10/M11 aus
  `BEYOND_KL_QUANT_FIDELITY.md` §2).

## 2. Die vier Endpunkte des Kriteriums

| Name | Definition | Rolle |
|---|---|---|
| `mean` | `mean(KL_A − KL_B)` über alle Positionen, mit 95-%-Intervall | Baseline, unverändert (G1: bestehen) |
| `tail` | `mean(KL_A − KL_B)` über den **schlechtesten 1 % der Positionen nach KL_B** | primärer Endpunkt (gepaartes Tail-Mittel, ΔCVaR99) |
| `mass` | `mean(KL_A − KL_B)` über die übrigen 99 %, mit **einseitiger** 95-%-Obergrenze `U_mass` | Gegenprobe |
| `p99_A`, `p99_B` | 99. Quantil je Arm | **beschreibend, kein Tor** (G1) |

Zusätzlich, nur als Diagnose und ohne Tor: `flip` (Top-1 weicht vom Anker ab) und McNemar zwischen
A und B über dieselben Positionen. Ein Vorzeichenwechsel zwischen `tail` und `p99` wird als
**Sign-Inversion** ausgewiesen, nicht als Grund, den Hebel zu verwerfen — genau dieser Fall ist bei
uns gemessen (C bei 128K) und erklärt, warum p99 kein Tor sein darf.

Die Auswahl der Tail-Positionen passiert **nach KL_B**, nicht nach KL_A: sonst würde ein Arm, der
seine Fehler neu verteilt, seine eigene Stichprobe wählen. Bei exakt 131.060 Positionen sind das
1.311 Positionen; die Klammerung ist gerundet wie in `kv_g1.py`/`kv_tail.py`.

## 3. Entscheidungsregel (vor der Auswertung fixiert)

Ein Hebel **geht weiter**, wenn **C1 und C2** gelten:

- **C1 — Tail:** `tail < 0` **und** die **einseitige** 95-%-Obergrenze von `tail` liegt unter 0
  (`t_{.95,7} = 1,895`; bei 8 Segmenten, sonst Normalnäherung mit Hinweis im Ausdruck).
- **C2 — Masse:** `U_mass ≤ +0,0010 nats`, ebenfalls einseitig (dieselbe Schwelle wie T2 im
  Zentrierungsprotokoll).

Sonderfälle, die ausgewiesen, aber nicht als „weiter" gewertet werden:

- C1 erfüllt, C2 nicht: **Tail-Gewinn gegen Massenpreis** → nur eine *selektive* Variante des
  Hebels ist noch wert, gemessen zu werden (der Fall `C` bei 128K).
- Kein C1, C2 erfüllt: **kein Tail-Gewinn** → Hebel ablegen, auch wenn der Mittelwert sinkt.
- Vorzeichenwechsel `tail`/`p99` oder ein Flip-Befund, der dem Tail widerspricht: **Sign-Inversion**
  vermerken; die nächste Stufe ist der Mechanismustest (§13 des Surveys), kein Score.

## 4. Kalibrierungsprüfung des Kriteriums selbst (vorab festgelegt)

Bevor S benutzt wird, muss sie an den vier bekannten Wahrheiten aus
`tools/bench/fixtures/beyond-kl-calibration.json` geprüft werden. Erwartung:

| Paar (A gegen B) | Wahrheit | Was S sagen muss |
|---|---|---|
| `q4lm32w` gegen `int8` | Parität | kein „weiter" (C1 scheitert oder Intervall um 0) |
| `s320r0` gegen `q4lm32w` | zertifizierter Verlust | kein „weiter", `tail > 0`, `mean > 0` |
| `q4lm8v` gegen `q4lm8k` | kein Unterschied | kein „weiter" |
| Leiter `q4lm8 > q4lm8k ≈ q4lm8v > q4lm32 > q4lm32w ≈ int8` | Ordnung | `mean` erhält die Stufen (`>` wenn über der Grenze, `≈` wenn darunter) |

Besteht S einen dieser vier Checks nicht, bleibt sie ein **beschreibendes Dashboard**, kein
Entscheidungskriterium; der bisherige Weg (Mean KL + T1/T2 im jeweiligen Protokoll) gilt weiter.
Ein Bestehen ist eine **Kalibrierung**, kein Beweis: alle Wahrheiten sind KL-Aussagen gegen fp16.

## 5. Was das Kriterium nicht kann

- Es verschiebt keine Auflösung. Unter der einseitigen Paritätsgrenze des Korpus (0,0020 nats bei
  32.746 Positionen, 0,00263 bei 131.060) entscheidet es nicht, sondern meldet „nicht auflösbar".
- Es ist kein Ersatz für Mean KL oder eine neue Gewichtung. G1 hat gezeigt, dass keines von neun
  Merkmalen die vier Kalibrierungspaare besteht; S kombiniert zwei bereits geprüfte Größen mit
  einer expliziten Regel, sie erfindet keinen Score.
- Es ersetzt nicht den Vollvokabular-Anker (G2) und nicht das funktionale Ground Truth (G3/G4).
- Die Tail-Auswahl nach KL_B ist eine Definition; bei Armen mit sehr unterschiedlichem Niveau
  vergleicht sie verschiedene Absolute, aber dieselben *Ränge*. Das ist beabsichtigt und wird
  bei jedem Bericht mit den absoluten `tail_B`-Werten ausgewiesen.

## 6. Ergebnis (29.11.2026): S verworfen, S2 post hoc, nicht übernommen

**§4 konnte nicht ausgeführt werden.** Die Roh-TSVs der vier eingefrorenen G1-Paare liegen nicht
mehr auf der Platte; im Fixture stehen nur die gepinnten Zahlen. Es wurde deshalb nichts
nachgerechnet und kein Bestehen behauptet. Stattdessen wurden sechs vorhandene Paare mit
bekanntem Ausgang bewertet (`pairs.json`, `python tools/kv_criterion.py --pairs-config
docs/bench-results/2026-11-29-kv-criterion/pairs.json --json <out.json>`). Rohausdruck:
`Strata-data/bench/kv-criterion-live-2026-11-29.json` (außerhalb Git, wie alle Rohläufe).

| Paar (A − B) | Einheit | mean ΔKL [95 %] | tail (1 %) | Masse (U₉₅) | S | Bekannte Wahrheit |
|---|---|---:|---:|---:|---|---|
| 128K Fenster − Grid | Position | −0,00921 [−0,01240, −0,00602] | −2,71975 | +0,01818 (+0,01987) | **abgelehnt** | positiver Befund des PRs |
| 128K C − kein C | Position | −0,00004 [−0,00317, +0,00309] | −2,32230 | +0,02342 (+0,02522) | abgelehnt | richtig (Mittel flach) |
| 128K C, text-passende Tabelle | Position | +0,00049 [−0,00260, +0,00358] | −2,25101 | +0,02324 (+0,02504) | abgelehnt | richtig |
| v1 Fenster − Grid | Segment | −0,02036 [−0,03298, −0,00773] | −0,88738 | −0,01159 (−0,00647) | angenommen | richtig |
| v1 C, fremde Tabelle | Segment | +0,00003 [−0,00104, +0,00109] | −0,21005 | +0,00215 (+0,00424) | abgelehnt | richtig (Mittel flach) |
| v1 C, passende Tabelle | Segment | −0,00352 [−0,01041, +0,00336] | −0,53182 | +0,00182 (+0,00325) | abgelehnt | richtig (nicht auflösbar) |
| t2 128K Fenster − Grid | Position | −0,01656 [−0,02019, −0,01292] | −3,35202 | +0,01714 (+0,01889) | **abgelehnt** | unbenutzter Prüfling für S2; S2 bestanden |
| t2 128K C − kein C | Position | +0,00355 [+0,00019, +0,00691] | −2,23983 | +0,02622 (+0,02823) | abgelehnt | richtig (klarer Mittelverlust, p99 hoch) |

**S ist als Tor verworfen**, weil es den Hebel ablehnt, den der PR trägt: das 128K-Fenster
gewinnt −2,72 nats im Tail und netto −0,0092 nats im gepaarten Mittel, zahlt aber +0,018 nats in
den übrigen 99 %. Die absolute Massen-Schwelle (+0,0010) stammt aus dem Zentrierungsprotokoll, in
dem der Mittelwert flach war; für einen Hebel, dessen Gewinn aus dem Tail kommt, ist sie die
falsche Bedingung.

Zwei Befunde, die **beschreibend** bleiben: bei den beiden 128K-C-Paaren zeigt p99 nach oben
(2,0186 gegen 1,9837; 1,9940 gegen 1,9837), während das Tail-Mittel nach unten zeigt
(„Sign-Inversion"). Top-1 weicht beim 128K-Fenster in 885/1063 discordanten Positionen ab
(exakter McNemar p ≈ 6,0 · 10⁻⁵). Das ist eine Diagnose, kein Endpunkt: G1 hat `flip` am
Paritätspaar und `flip_m1` am zertifizierten Verlust scheitern lassen.

**Post-hoc-Einschränkung des Tail-Mittels** (aus Gerds PDF, §15 des Surveys, mit unseren 128K-TSVs
nachgerechnet): die Auswahl der schlechtesten 1 % nach KL_B ist regressionsanfällig. Für das
128K-C-Paar gilt ρ(KL_A, KL_B) = 0,5678 bei Varianzverhältnis 0,9902; die Regression sagt 3,1497
nats unter C vor, gemessen sind 3,1723 — ein Grossteil des Tail-Unterschieds folgt schon aus der
Auswahl, während der marginale p99 steigt und das Mittel flach bleibt. Das Tail-Mittel bleibt
deshalb ein Steuerungssignal, kein Beleg für eine echte Verbesserung.

### Revision S2 — post hoc aus sechs Paaren, auf `t2` geprüft

1. **Tor:** das G1-validierte gepaarte Mittel, `mean < 0` **und** obere 95-%-Grenze < 0.
2. **Steuerungssignal (kein Tor):** das gepaarte Tail-Mittel; es sagt, *wo* gewonnen wird.
3. **Nur mitgeliefert:** Masse, p99, Top-1/McNemar, Sign-Inversion.
4. **Nicht auflösbar** heißt: Intervall des Mittels schließt 0 ein → kein Einbau, kein Urteil
   über den Hebel.

Mit S2 ordnen die sechs Paare richtig ein: beide Fenster-Paare angenommen, alle vier C-Arme
abgelehnt — bei keinem liegt die Obergrenze des Mittels unter 0 (zwei flach, zwei mit breiterem
Intervall). S2 ist **nach** dem Sehen dieser Daten formuliert
und braucht vor der Übernahme einen unbenutzten Prüfling. Dafür ist vor dem Lauf fixiert:

- Der nächste 128K-Text `cwe-128k/t2` aus `2026-11-29-q4u32w-replication/README.md` wird mit
  `q4u32w` gegen `q4u32` verglichen. Erwartung: `mean < 0` mit Obergrenze < 0 — dann ist S2
  **bestanden**, auch wenn die Masse zahlt.
- Ist das Mittel nicht auflösbar, zählt das Ergebnis als **unentschieden**, nicht als Bestehen
  und nicht als Widerlegung; das Tail-Mittel allein darf nicht zum Einbau führen.
- Zeigt `t2` einen klaren Mittelverlust, ist S2 verworfen und das bestehende Tor (T1/T2, H1–H5)
  bleibt allein gültig.

**Ergebnis der festgelegten Prüfung (30.11.2026): S2 bestanden.** Der zweite 128K-Text `cwe-128k/t2`
wurde vor dem Lauf als unbenutzter Prüfling festgelegt (`2026-11-29-q4u32w-replication/README.md` §9).
Der Vergleich `q4u32w − q4u32` ergibt über 131.055 Positionen
`mean = −0,016560`, 95 % `[−0,020195, −0,012925]`, `t = −8,93`: das Mittel ist negativ und die
obere Grenze liegt unter 0. Das Tail-Mittel ist `−3,35202` (Steuerungssignal), die Masse zahlt
`+0,01714` — genau die Konstellation, die S fälschlich abgelehnt hätte. Nach der vor dem Lauf
fixierten Regel ist S2 damit **bestanden** und wird als Auswerteregel für weitere KV-Hebel
übernommen: Tor bleibt das G1-validierte gepaarte Mittel, das Tail-Mittel bleibt beschreibend.
Sie ersetzt weder T1/T2 noch H1–H5 und ändert keinen Default und keinen PR-Inhalt. Ein bestandener
Prüfling ist eine Prüfung, keine Mehrfachvalidierung.

S bleibt dagegen **verworfen**: auch auf `t2` lehnt die absolute Massen-Schwelle den Hebel ab, den
der PR trägt. §3 beschreibt S als Negativbefund. Rohausdruck aller acht live Paare:
`Strata-data/bench/kv-criterion-live-2026-11-30.json` (außerhalb Git).
