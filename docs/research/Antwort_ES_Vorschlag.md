# Antwortmail: ES99 / ES99.9 als Steuergröße

**An:** Kollegin/Kollege (Absender des ES-Vorschlags)
**Betreff:** Re: ES99/ES99.9 als Steuergröße für die KV-Codecs — ausgewertet auf unseren vorhandenen Läufen

Hallo,

danke für den Vorschlag, er ist angekommen und wir haben ihn übernommen — rückwirkend, ohne neue
GPU-Läufe. Kurz, was wir gemacht haben und was dabei herauskam. Die vollständigen Zahlen und
Skripte liegen im Repo (Pfade unten).

**Vorgehen.** Wir haben die Regeln *vor* der Auswertung festgeschrieben (Definitionen, Fragen,
Annahmeregeln), dann alles rückwirkend aus den vorhandenen Reihen gerechnet: `t1` (128K, 131.060
Positionen), `t2` (zweiter 128K-Text, 131.055) und `v1` (natürlicher Text, 4.995). ES99/ES99.9
exakt mit anteiliger Gewichtung an der Quantilgrenze, jeder Arm mit seinem **eigenen** Tail,
Intervalle aus einem gepaarten **Non-overlapping** Block-Bootstrap (feste, nicht überlappende
Blöcke: 4096er-Blöcke, 2.000 Resamples, Seed 20261201). Die Harness trägt jetzt `expected_shortfall()`
und einen opt-in Subcommand `es`.

**Das wichtigste Ergebnis.** Euer Ansatz „jeder Arm definiert seinen eigenen Tail" ist der bessere
Ansatz — und er nimmt unserem eigenen Tail-Befund die Grundlage. Für die Mittelwert-Kalibrierung
(C) sah das *bedingte* Tail-Mittel (Tail nach der KL des Vergleichsarms ausgewählt) einen Gewinn
von −2,32 nats. Mit dem marginalen ES, also eurem Definitionsprinzip, sieht man:

| Paar | bedingtes Tail-Mittel | ΔES99 (eigener Tail) | ΔES99.9 (eigener Tail) |
|---|---:|---:|---:|
| t1 C − ohne C | −2,3223 | −0,0093 [−0,2869, +0,2688] | −0,1226 [−0,5394, +0,2930] |
| t2 C − ohne C | −2,2398 | **+0,3231 [+0,0301, +0,5789]** | −0,0217 [−0,4037, +0,3889] |
| v1 C − ohne C | −0,3407 | +0,0888 [−0,0083, +0,4265] | +1,1995 [+0,0645, +3,7208] (fünf Blöcke) |

Die Zentrierung senkt die Schwere **ihrer eigenen** Extremfehler also nicht — auf `t2` ist ES99
unter C signifikant schlechter. Der „Tail-Gewinn" war ein Auswahl-Effekt: der Tail wurde nach dem
Vergleichsarm ausgewählt, und Positionen, die dort zufällig hoch liegen, fallen im anderen Arm zur
Mitte zurück. Selbst beim Fenster, wo der Effekt echt ist, übertreibt das bedingte Tail-Mittel um
das Zwei- bis Fünffache (−2,72 gegen marginales ΔES99 −0,53 auf `t1`, −3,35 gegen −1,24 auf `t2`).

Zwei Einschränkungen zu den Intervallen, der Kollege hat sie zu Recht angemerkt: Das Verfahren ist
ein **Non-overlapping** Block Bootstrap (feste, nicht überlappende Blöcke) — die Bezeichnung
„Moving-Block" war falsch, sie ist korrigiert. Und bei `v1` gibt es nur **fünf** resampelbare
Segmente, also fünf Blöcke; die `v1`-Intervalle sind entsprechend grob und **nur Andeutung, kein
Test**. Keine der Aussagen unten stützt sich auf sie — der Befund trägt an `t1` und `t2` (32
Blöcke), also bei 128K.

**Zur Hierarchie.** Ein Punkt aus eurer Tabelle halten wir nach der Messung für nicht gedeckt:
ES99 ordnet in **allen vier** Inventaren genauso wie die Mean-KL (Kendall τ = +1,000) — es ist als
Ranginstrument redundant. Das hatten wir schon früher gesehen (ρ = 0,982 gegenüber mean); ES99
sortiert auch dort nicht um, wo mean sortiert. ES99.9 sortiert zwar um (τ zwischen +0,333 und +0,667), aber nur
innerhalb des Rauschens oder in der Richtung „schlechter". Auflösbar ist es erst bei 128K
(131 Positionen im Tail, Effekte ab ~0,5 nats); bei 5.000 Positionen sind es 4 Tail-Positionen —
dort ist ES99.9 keine steuerbare Größe.

Die Mean-KL bleibt bei uns deshalb das **Tor**, nicht nur die Bestätigung: sie ist die einzige
Kennzahl mit einer zertifizierten Endpunkt-Kalibrierung (G1: sie muss einen bekannten Verlust
ablehnen und Parität bestehen). Für ES **läuft diese Prüfung nicht**, weil die Rohläufe der
G1-Paare nicht mehr auf der Platte sind — das ist als „nicht gelaufen" dokumentiert, nicht als
Bestanden. Würden wir die Mean-KL auf „Bestätigung" abwerten, verlören wir das einzige validierte
Tor und bekämen ein unkalibriertes an die Stelle.

**Was wir übernommen haben.** Genau eine Sache, und sie ist eine Korrektur:

1. **ES99.9 (eigener Tail)** — Extrem-Schwere, ab 128K sinnvoll, Tail-Anzahl immer mitschreiben.
2. **ES99 (eigener Tail)** — Schwere des Tail.
3. **gepaartes Mean-KL** — Tor (G1-validiert).
4. **p99** — sekundäre Vergleichsgröße.
5. **Block-MSE** — Diagnose.

Das **bedingte Tail-Mittel fliegt raus** als Steuerungssignal und wird durch das marginale
ES99/ES99.9 ersetzt. Damit stimmen wir euch in der Sache zu: Das, was unsere Tail-Aussagen bisher
verdeckt hat, war nicht die Mean-KL, sondern die Art, wie wir den Tail ausgewählt haben. Und euer
Kernsatz deckt sich mit unserem Befund, dass die schlechtesten 1 % rund 79 % der mittleren KL
tragen — „Schwere minimieren, nicht Rekonstruktionsgenauigkeit" ist für uns plausibel.

**Was wir nicht behaupten.** Gemessen ist die Schwere der KL-Abweichung gegen fp16, nicht die
Schwere von Endfehlern in einer Aufgabe; ein Modell, eine Karte; keine neuen Läufe; keine Korrektur
über die 18 Vergleiche.

**Nächster Schritt, wenn ihr wollt.** ES dieselbe Zertifizierung fahren zu lassen wie die Mean-KL:
die G1-Armen (Loss, Parität, No-Difference) einmal neu laufen lassen und ES daran prüfen. Erst dann
ist ES ein Kandidat für ein Tor statt für ein Signal. Das ist ein GPU-Tag auf einer Karte; sagt
uns Bescheid, ob wir das angehen — wir würden es in der Reihenfolge eines neuen, vorregistrierten
Protokolls machen.

**Wo das steht** (unser Fork, Branch `stabilize_q4u32`, noch nicht in upstream):
`docs/bench-results/2026-12-01-kv-es/README.md` (Regeln und Ergebnis),
`docs/research/KV_TAIL_SEVERITY_FINDING.md` (der Befund in einer Seite),
`tools/kv_es.py` (Werkzeug), `terminal/tools/quant_quality.py` (`expected_shortfall()`, Subcommand
`es`). Den Rohausdruck halten wir außerhalb des Repos.

Wenn ihr die Zahlen selbst nachrechnen wollt: die Skripte sind im Repo, die Eingangs-TSVs liegen
lokal — wir schicken den Pfad und den Aufruf gern separat.

Viele Grüße
