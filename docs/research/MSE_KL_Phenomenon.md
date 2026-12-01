# Mail an einen befreundeten ML-Doktoranden: das MSE-gegen-KL-Phänomen

*(Entwurf zum Versenden; die Zahlen sind unsere eigenen Messungen, die Quellen in Klammern.)*

---

**Betreff:** Warum bewegt 45 % weniger Quantisierungsfehler die KL um 0,06 %? — eine Frage an dich

Hallo,

du hast dich zuletzt mit der Interaktion von Quantisierungsfehlern und den Ausgabeverteilungen von
LLMs beschäftigt, und wir haben hier einen Befund, der uns nicht ins Bild passen will. Wir würden dich
bitten, einmal darüber nachzudenken — uns fehlt die mechanistische Erklärung, und ohne sie können wir
einen ganzen Hebel nicht sauber bewerten.

## Was wir messen

Setup: ein 4-Bit-KV-Cache über der Hadamard-Rotation, Schritt **pro 32er-Block gefittet** (eine
kleinste-Quadrate-Passe statt max|x|), plus ein Fenster, das die jüngsten 256 und die ersten 64 Zellen
jeder QSA-Schicht als exaktes fp16 hält. Bewertet wird teacher-forced über **131.060 Positionen** eines
128K-Textes, als KL je Position gegen den fp16-Lauf (Top-64-Unterstützung), also ein direkter
Vergleich der Ausgabeverteilungen. Der Codec ist öffentlich: **Pull Request
[#7431](https://github.com/Niko1221/Strata/pull/7431)** in Strata
(„[Engine] opt-in q4u32 / q4u32w KV formats: a fitted 4-bit step and the exact-cell window"), er ist
opt-in und ändert keine Defaults — genau die beiden Formate sind dort implementiert, inklusive des
Fensters und des gefitteten Schritts.

Zum Einordnen der Zahlen: Modell Swift-Qwen3.8-Flash-Next (IQ3_XXS-Packs), 12 QSA-Schichten, 2 KV-Heads,
Head-Dimension 256, Blockweite 32 Werte, gemessen auf einer RX 9060 XT (gfx1200, Windows, ROCm 7.2).
Der Block-MSE ist der Fehler des Writers pro 32er-Block, die KL ist die Ausgabeverteilung gegen fp16 —
beide auf denselben Zellen.

Der eingeführte Störer ist eine **per-(Schicht, Head, Kanal) konstante Verschiebung** der gespeicherten
K- und V-Zeilen vor der Rotation (im V-Fall mit exaktem Add-back auf die Ausgabe). Das ist die
Mittelwert-Kalibrierung `C`.

Gemessen (beide Arme, gleiches Binary, dieselben Ids, gepaart über dieselben Positionen):

| Größe | ohne C | mit C | Änderung |
|---|---:|---:|---:|
| **Block-MSE des Writers** (K) | — | — | **−31,5 %** |
| **Block-MSE des Writers** (V) | — | — | **−61,6 %** |
| Mean-KL gegen fp16 | 0,069493 | 0,069453 | **−0,000040 nats (−0,058 %)** |
| KL-p99 | 1,9844 | 2,0187 | +1,7 % (schlechter) |
| schlechteste 1 % der Positionen (KL nach ohne-C) | 5,4972 | 3,1747 | **−2,322556 nats** |
| die übrigen 99 % | 0,014692 | 0,038101 | **+0,023409 nats** |
| Korrelation ΔKL zu KL(ohne C) | | | **−0,469** |

Die Zellebene und die Modellebene zeigen also in **verschiedene Richtungen**: der Quantisierungsfehler
der gespeicherten K/V-Zeilen fällt um 30–60 %, und die Ausgabeverteilung bewegt sich um 0,058 %.

## Warum das nicht passt

Erste Ordnung für eine kleine Logit-Störung δ ist

    KL(p ‖ q) ≈ ½ · δᵀ (diag(p) − p pᵀ) δ  ≈ ½ · Var_p(δ),

also proportional zur **Fehlerenergie** der Logits. Die Logit-Fehler selbst sind
`δ = Σ_j q_j δk_j` pro Head, im Erwartungswert `E[δ²] = tr(Q·D)` mit `Q = E[q qᵀ]` (der
Query-Sekundärmatrix je Schicht) und `D = diag` der Fehler-Varianzen je Kanal. Wir haben `tr(Q·D)`
tatsächlich gemessen (es ist die Größe, die die Literatur als `δkᵀ M δk` optimiert): eine bessere
Rotation könnte es um 10–20 % senken.

Nach der Formel müsste sich die KL bei einer 47 %-igen Änderung der Fehlerenergie um etwa 47 % bewegen.
Gemessen sind **0,058 %**. Die Elastizität `ΔKL/KL ÷ ΔMSE/MSE` ist **0,0013** — die KL bewegt sich um
den Faktor **~780** weniger als der Fehler. Wir extrapolieren aus dieser Zahl (eine 20-%-Verbesserung
wäre ~0,00002 nats, weit unter der Auflösung des gepaarten Tests von 0,00263 nats), aber ehrlich
gesagt: **wir wissen nicht, warum die Lücke da ist.** Und das ist der Punkt, an dem wir deine Hilfe
brauchen.

## Unsere Hypothesen (keine davon ist geprüft)

1. **Selektion dominiert, nicht der Wertfehler.** Unser Codec wählt pro Query die Zellen über einen
   Indexer (QSA) aus den 64 wichtigsten Blöcken. Eine kleine Änderung der Scores kann die *Auswahl*
   kippen — das ist eine diskontinuierliche Wirkung, die nicht dem Wertfehler folgt. Passt dazu: der
   **Tail** bewegt sich stark (−2,32 nats auf den schlechtesten 1 %), die Masse bezahlt (+0,023 nats).
2. **Fehlerkollision über die 64 gewählten Zellen.** Die Ausgabe ist ein gewichtetes Mittel; kleine,
   teils unabhängige Fehler können sich teilweise ausmitteln, während ein einzelner Zellfehler
   quadratisch in die MSE eingeht.
3. **Softmax-Invarianz.** Die konstante Verschiebung pro Head verschiebt alle Scores eines Heads um
   denselben Betrag — die Aufmerksamkeitsgewichte sind invariant. Für K ist `C` also nur über den
   Quantisierungsfehler wirksam (das haben wir analytisch geprüft), nicht über die Scores direkt.
4. **Das Fenster.** Die jüngsten 256 Zellen (die mit den höchsten Gewichten) sind exakt gespeichert;
   die quantisierten Zellen sind die alten, klein-gewichteten. Ihr Fehler ist schon heruntergewichtet,
   bevor er die Ausgabe erreicht.

## Worum wir bitten

1. **Gibt es eine bekannte Ableitung oder Messung zur „Trägheit" der KL gegenüber einem
   per-Kanal-Versatz in einem KV-Codec?** Unsere Formel sagt Proportionalität zur Fehlerenergie, unsere
   Messung sagt den Faktor 780 dagegen. Welche Vereinfachung in der Formel trägt die Schuld — oder ist
   unsere Messung nicht das, was die Formel beschreibt?
2. **Passt das Tail-gegen-Masse-Muster zur Selektions-Hypothese?** Welcher Mechanismus würde die
   *schlechtesten* Positionen verbessern und die *Masse* verschlechtern? (Wir sehen Korrelation −0,469
   zwischen ΔKL und KL(ohne C): je schlechter die Position, desto stärker der Gewinn.)
3. **Was ist der richtige Endpunkt für die Tail-Qualität eines KV-Codecs?** Wir bewerten KL-p99 gegen
   fp16; die Literatur zu Quantisierung berichtet meist Accuracy und (Wiki-)Perplexität — keine Tail-
   KL. Wäre eine andere Größe (Tail-Mittel, McNemar, Score-Marge) ehrlicher?
4. **Was würde die Selektions-Hypothese widerlegen?** Der naheliegende Test: die Auswahl fixieren und
   nur die Wertfehler vergleichen (die Selektion am fp16-Lauf festnageln, dann die quantisierten Werte
   durchlaufen lassen). Wir können das im Engine umsetzen — würdest du das für den richtigen Test
   halten, und was müsste man dabei beachten?

## Was wir liefern können

- Den **Code**: der Codec ist öffentlich als
  [PR #7431](https://github.com/Niko1221/Strata/pull/7431) (Strata); die Mess-Harness (`quant_quality`)
  liegt in demselben Repo.
- Die **KL-Serien je Position** für drei Arme (fp16, ohne C, mit C) über 131.060 Positionen — also die
  rohe Verteilung, nicht nur die Kennzahlen.
- Die **Zell-Dumps** (die rotierten K/V-Zeilen) und die **Query-Sekundärmatrizen** je Schicht, damit man
  `tr(Q D)` und die Fehlerprofile selbst rechnen kann.
- Die Skripte für alles (im Repo unter `docs/bench-results/2026-11-28-q4u32w-centering-tail/analysis/`),
  damit die Zahlen reproduzierbar sind.
- Einen weiteren Lauf, falls du ein Experiment vorschlägst — wir haben die Harness und die Zeit.

Wenn du magst, können wir auch kurz telefonieren; die Frage ist im Kern eine Zeile Mathematik gegen
drei Messpunkte, und irgendwo dazwischen liegt das, was wir übersehen.

Viele Grüße

---

**P.S. für dich (nicht Teil der Mail):** die Zahlen stammen aus
`docs/bench-results/2026-11-28-q4u32w-centering-tail/README.md` (§5, §7),
`docs/bench-results/2026-11-29-q4u32w-replication/README.md` (§5, §7) und
`docs/research/KV_MEAN_CALIBRATION_SURVEY.md` (§3, §11). Die Skripte sind im Repo. Wenn die Antwort
kommt, gehört sie in den Survey als neue Sektion — die Hypothesen oben sind als offen markiert, nicht
als Ergebnis.

**Update (29.11.2026):** die Antwort ist gekommen und steht als externe Einschätzung in
`KV_MEAN_CALIBRATION_SURVEY.md` §12. Daraus folgen ein Kriterium (§13) und ein Mechanismustest (§14).
Das Kriterium ist an sechs vorhandenen Paaren geprüft und als Tor verworfen worden; die Mail selbst
bleibt hier unverändert als damaliger Entwurf stehen. Eine zweite externe Analyse liegt als
`Kollege-Gerds-KV-Cache-Quantisierungsanalyse.pdf` vor (Gemini-Transcript) und ist in §15 des
Surveys einsortiert; sie empfiehlt denselben Oracle-Test, und ihre Regressions-Erklärung wurde mit
unseren eigenen Zahlen nachgerechnet. **Update (30.11.2026):** die Revision S2 hat den vor dem Lauf
festgelegten zweiten 128K-Text bestanden (§13); das ändert nichts am verworfenen Kriterium S und
am Zurückweisungsbeschluss für die Zentrierung. **Update (01.12.2026):** mit dem marginalen
Expected Shortfall (eigener Tail je Arm) ist gemessen, was die Antwort oben nur nahelegte: die
Zentrierung senkt die Schwere der eigenen Extremfehler nicht — der „Tail-Gewinn" von −2,32 nats war
ein Auswahl-Effekt des bedingten Tail-Mittels, auf dem zweiten 128K-Text ist ES99 unter C sogar
signifikant schlechter. Kanonisch: `docs/research/KV_TAIL_SEVERITY_FINDING.md`.
