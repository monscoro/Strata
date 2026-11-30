# Zweiter, unabhängiger Datensatz: das Fenster und die Zentrierung (vorregistriert, 2026-11-29)

Zwei positive Befunde stammten bislang aus **einem** 128K-Text (`cwe-128k/t1`); §9 ergänzt den
zweiten 128K-Text (`cwe-128k/t2`).

1. **Das Fenster (`q4u32w`) ist dem reinen Grid (`q4u32`) voraus**: −0,0092077 mean KL über 131.060
   Positionen (95 % CI [−0,012395, −0,006020], `t = −5,66`, McNemar 1.063 gegen 885).
2. **Die Zentrierung senkt den Tail, zahlt aber die Masse**: die schlechtesten 1 % der Positionen
   (nach KL ohne C) verbessern sich um 2,32 nats (5,4972 → 3,1747, 74 % besser, Korrelation −0,47),
   die übrigen 99 % zahlen +0,023 nats, das Mittel bleibt flach und der p99-Quantil steigt leicht.

Diese Datei legt fest, **wie beide Befunde auf unabhängigen Daten geprüft werden**, bevor die Zahlen
da sind. Zwei Datensätze, in dieser Reihenfolge:

| # | Datensatz | Art | Positionen | Zweck |
|---|---|---|---:|---|
| V | `v1` (agent, code, docs, english, multilingual) | **natürlicher Text**, 5 Segmente | 5.000 | billiger Corpus-Typen-Check |
| T | `cwe-128k/t2` | synthetisch, zweiter 128K-Text | ~131.000 | Wiederholung des A/B auf 128K |

Die Reihenfolge ist Absicht: V ist in ~15 min fertig und kann entscheiden, ob der Arm mit der
Zentrierung auf T überhaupt sinnvoll ist.

## 1. Arme (in beiden Datensätzen identisch)

| Arm | `--kv` | Env | Bedeutung |
|---|---|---|---|
| `fp16` | `fp16` | — | Referenz (kein KV-Codec) |
| `q4u32` | `q4u32` | — | reines 4,5-Bit-Grid |
| `q4u32w` | `q4u32` | `STRATA_KV_WINDOW=1` | Grid + exaktes Fenster (256/64) |
| `q4u32w-c` | `q4u32` | `STRATA_KV_WINDOW=1`, `STRATA_KV_CENTER=<center-table.bin>` | Fenster + Mittenkalibrierung |

Alles andere ist in allen Armen gleich: Engine `terminal/engine/strata.exe` (`0.1.63-q4u32`, SHA
`3f3a336a…`, derselbe Binary wie der A/B vom 25.11. und der 128K-Lauf vom 28.11.), Modell
`swift-iq3_xxs`, `quant_quality.py run`, `--prefill 6144`, `--topk 64`, `--max-context 131072`,
`STRATA_KV_WINDOW_S=256`, `STRATA_KV_WINDOW_R=64`, `STRATA_KV_WINDOW_BATCH=6144`,
`STRATA_VERIFY_ASYNC_LAUNCH=1`, CPU-Experten (ein Slot), kein MTP-Draft, kein Prompt-Cache.

Die Kalibrier-Tabelle ist die vom 28.11. (`2026-11-28-q4u32w-centering-tail/center-table.bin`, aus
**cwe-4k s00**). Sie ist für beide Datensätze out-of-sample; für V zusätzlich out-of-corpus
(natürlicher Text statt der synthetischen RULER-Texte).

## 2. Entscheidungsregeln (vor dem Lauf fixiert)

**H1 — das Fenster repliziert sich.** `d = KL(q4u32w) − KL(q4u32)` gepaart über die Positionen des
Datensatzes. Das Fenster gilt als repliziert, wenn `mean(d) < 0` **und** die obere 95-%-Grenze des
t-Intervalls über die Positionen `< 0` ist. (Der A/B vom 25.11. verlangte zusätzlich einen
Block-Bootstrap; der kommt hier nicht zum Einsatz, weil V mit 5.000 Positionen zu wenige Blöcke hat.)

**H2 — der Tail-Befund repliziert sich.** Mittlerer ΔKL (`KL(q4u32w-c) − KL(q4u32w)`) auf den
schlechtesten 2 % der Positionen, ausgewählt nach dem KL **ohne** Kalibrierung. Der Tail-Befund gilt
als repliziert, wenn dieser Mittelwert `< 0` ist.

**H3 — der Massenpreis repliziert sich.** Derselbe ΔKL auf den übrigen 98 % der Positionen. Er gilt
als repliziert, wenn er `> 0` ist.

**H4 — der p99-Quantil bleibt, wie er ist.** `KL p99` (gegen fp16) je Arm; nur berichtet, kein Tor.

Ein Datensatz gilt als **bestätigt**, wenn H1 erfüllt ist (das Fenster ist der positive Befund, den
der PR trägt) **und** H2/H3 dieselbe Richtung zeigen wie auf `t1`. Widerspricht ein Datensatz H2 oder
H3, gilt der Tail-Befund als **nicht stabil** und die Zentrierung bleibt draußen — auch dann, wenn
H1 erfüllt ist.

## 3. Was dieser Lauf nicht behauptet

- **V ist klein.** 5.000 Positionen auf 1.000-Token-Segmenten: die Auflösung eines Mittelwerts liegt
  bei ~0,05 nats (die Streuung der Positionen), nicht bei 0,0010 wie im 128K-Lauf. H2/H3 sind deshalb
  Richtungstests, keine Signifikanztests; H1 wird als „bestätigt" nur mit einem CI unter 0 gelesen.
- **V misst einen anderen Corpus-Typ** (natürlicher Text, 5 Dokumente) — das ist der Zweck, aber ein
  Ergebnis auf V ist kein 128K-Ergebnis.
- **Ein Lauf je Arm je Datensatz.** Keine Wiederholung, keine Fehlerbalken über Läufe.
- **Die Kalibrier-Tabelle ist eine.** Ihre Herkunft (cwe-4k s00) ist ein Teil des Ergebnisses: eine
  Tabelle, die nur für den Text gilt, hätte auf T nichts gebracht.

## 4. Dateien

- `config.json`: Engine, Modell, ROCm-Bibliotheken (wie der A/B vom 25.11.).
- `run-repl.py`: startet die fünf Arme des gewählten Datensatzes, schreibt TSVs, `.seg.json` und ein
  Manifest. `REPL_SET=v1|t2` wählt den Datensatz, `REPL_ONLY=<arm>` setzt einen Arm fort. Der fünfte
  Arm (`q4u32w-cv1`) gehört zu H5 (§6) und wurde für beide Datensätze gefahren.
- `eval-repl.py`: rechnet H1–H4 aus den vier Hauptarmen.
- `eval-cv1.py`: beschreibt den fünften Arm (H5) ohne Tor; für `t2` in §9 nachgetragen.
- Die TSVs, `.seg.json`, `manifest.json` und die Compare-/Paired-Ausgaben liegen unter
  `C:\Users\krone\git\Strata-data\bench\2026-11-29-q4u32w-replication\` (groß, nicht im Git).

## 5. Ergebnis V — der natürliche Korpus (`v1`, 29.11.2026)

Vier Arme, 4.995 Positionen (5 Segmente à 1.000 Token: agent, code, docs, english, multilingual), Engine
`3f3a336a…`, 225,0 / 205,7 / 221,0 s je Arm (der fp16-Arm lief vor dem Manifest, ~180 s).

| Arm | mean KL | KL p99 |
|---|---:|---:|
| `q4u32` | 0.045738 | 0.6340 |
| `q4u32w` | 0.025383 | 0.3498 |
| `q4u32w-c` | 0.025409 | 0.3422 |

**H1 — das Fenster repliziert sich: PASS.** `mean(KL(q4u32w) − KL(q4u32)) = −0,020355`, 95 %
`[−0,025877, −0,014834]`, `t = −7,23` über 4.995 Positionen. Auf `t1` (128K) war es −0,0092077
(`t = −5,66`); auf natürlichem Text ist der Vorsprung **größer**, nicht kleiner. Der p99 folgt: 0,6340
(Grid) gegen 0,3498 (Fenster).

**H2 — der Tail-Befund repliziert sich: PASS.** Mittlerer ΔKL (`KL(q4u32w-c) − KL(q4u32w)`) auf den
schlechtesten 2 % der Positionen (n = 99, no-C-KL dort 0,6673): **−0,173859**. Dieselbe Richtung wie
auf `t1` (dort −2,32 nats auf den schlechtesten 1 %, KL 5,4972 → 3,1747).

**H3 — der Massenpreis repliziert sich: PASS.** Derselbe ΔKL auf den übrigen 98 % (n = 4.896, no-C-KL
dort 0,012403): **+0,003542**. Auch das ist dieselbe Richtung wie auf `t1` (+0,023 nats auf 99 %).
Gesamt-Mittel des Δ: **+0,000026** (flach), C besser in 51,6 % der Positionen — dasselbe Muster wie
auf `t1` (−0,000040, 53,9 %).

**H4 — p99 je Arm** (berichtet, kein Tor): `q4u32` 0,6340, `q4u32w` 0,3498, `q4u32w-c` 0,3422. Anders
als auf `t1` (dort 1,9837 → 2,0186, also leicht schlechter) ist der p99 mit C hier **minimal besser**;
der Unterschied ist der Kontext: bei 1.000 Token deckt das Fenster (256 recent + 64 sink) den grössten
Teil des Kontexts ab, bei 128K nicht.

**Bilanz:** Beide positiven Befunde — der Vorsprung des Fensters und der Tail-Gewinn der Zentrierung —
replizieren sich auf einem unabhängigen Datensatz *anderer Art* (natürlicher Text statt der
synthetischen RULER-Texte), mit derselben Richtung und mit Beträgen, die zur jeweiligen
Kontextlänge passen. Die Zentrierung bleibt damit draußen: ihr Muster (Tail besser, Masse schlechter,
Mittel flach) ist **stabil**, es ist kein Zufall, den man per Layer-Auflösung reparieren könnte.

**Grenzen dieses Laufs:** ein Lauf je Arm, 4.995 Positionen, ein Datensatz; die Auflösung eines
Mittelwerts liegt hier bei ~0,05 nats, nicht bei 0,0010 (die Streuung der Positionen) — H2/H3 sind
Richtungstests. Der fp16-Arm lief unter einem nebenläufigen pytest-Prozess (CPU): die Uhr war
dadurch verzögert, die Antworten nicht (alle vier Arme mit identischer Engine-Konfiguration:
`expert cache 1 slots`, gleiche VRAM-Zeile).

## 6. H5: die Kalibrierung auf dem billigen Text selbst (vorregistriert, 29.11.2026)

Die Tabelle des 28.11. stammt aus **cwe-4k s00** (synthetischer RULER-Text). Für `v1` ist sie
out-of-corpus. Die Frage, die daraus folgt: ist der Massenpreis der Zentrierung (+0,003542 nats auf den
98 % der Positionen, H3) ein **Tabellen-Mismatch** — die Tabelle passt nicht zum Text, also schiebt das
Abziehen einen Fremd-Bias in die Zellen — oder ist es die **Antwort des Codecs** auf eine Kalibrierung?

**H5 — die passende Tabelle beseitigt den Massenpreis.** Auf `v1` mit einer aus `v1`s eigenen Zellen
gebauten Tabelle (`center-table-v1.bin`, 4.995 Zellen je Layer) gilt der Hebel als *nicht* mehr
text-gebunden, wenn

- der Tail-Gewinn bleibt: der mittlere ΔKL auf den schlechtesten 2 % der Positionen (ohne C) `< 0`, **und**
- der Massenpreis verschwindet: der mittlere ΔKL auf den übrigen 98 % `≤ 0`,

womit das Gesamt-Mittel des ΔKL negativ würde. Bleibt der Massenpreis `> 0`, auch bei passender Tabelle,
ist er die Antwort des Codecs und nicht der Text — der Hebel bleibt dann geschlossen.

**Was die passende Tabelle kostet:** sie ist ein Artefakt, das der Nutzer liefern muss (im 128K-Fall: die
Offsets des eigenen Textes). Das ist Produktarbeit, kein Messproblem, und wird hier **nicht** bewertet.

**Der Test ist billig, weil `v1` billig ist:** 5 Segmente à 1.000 Token, ein Arm ≈ 3,5 min. Die Tabelle
entsteht aus einem Dump derselben fünf Segmente (`STRATA_KV_Q4_DUMP`), der pro Segment eine Datei
schreibt (der Dump wird je Engine-Prozess geöffnet) und danach über alle Records gemittelt wird.

**Zusätzlich gemessen (ohne Tor):** wie corpusabhängig ist die Tabelle überhaupt — der Vergleich der
v1-Tabelle mit der cwe-4k-Tabelle je Layer (Cosine, Rest) und der Block-MSE beider auf dem 128K-Slice
(Out-of-Text-transfer).

## 6b. Nebenbefund: der Mittelwert ist kein Ausreisser-Schätzer (29.11.2026, ohne Lauf)

Der naheliegende Test des Werkzeugs „C" war ein **robuster** Statistic je Kanal (Median oder getrimmtes
Mittel über die Token statt des Mittelwerts) plus Ausnahme der Ausreisser-Kanäle. Am selben Dump gemessen
(je Layer und Tensor):

| Variante der Tabelle | Block-MSE K | Verhält zur Mean-Tabelle |
|---|---:|---:|
| **Mittelwert** (unsere Tabelle) | **−32,98 %** | Referenz |
| Median über die Token | −32,68 % | −0,3 % Unterschied |
| getrimmt 10–90 % | −32,93 % | identisch |
| nur der „Excess" (Mean − Median) | **+0,71 %** | schlechter |

Der Grund: `Median|Mean| / Median|Median| = 0,94 … 1,04` je Layer — der Versatz ist ein **echter,
token-konstanter Kanalvektor** (ein Bias, kein Ausreisser). Der Statistik-Hebel existiert also nicht: der
Massenpreis kommt nicht aus einem schlechten Schätzer, sondern daraus, dass jeder Versatz jede Zelle
verschiebt. Die literaturkonforme Alternative ist deshalb nicht eine andere Statistik, sondern ein
**selektiver** Eingriff (Token-/Kanal-Eingriff) oder ein **Fehler-Formen** statt Verschieben — siehe
`docs/research/KV_MEAN_CALIBRATION_SURVEY.md` §3, §7, §9, §10.

## 7. Ergebnis H5 — die text-passende Tabelle (29.11.2026)

Die v1-Tabelle aus den 4.995 Zellen des natürlichen Textes selbst
(`center-table-v1.bin`, 12 Layer, 2 Heads × 256 Kanäle) gegen die cwe-4k-Tabelle, derselbe Arm
(`q4u32w-cv1`, 193,2 s, 4.995 Positionen), Referenz fp16:

| Arm | mean KL | KL p99 | > 1,0 | Δ Tail (schlechteste 2 %) | Δ Masse (übrige 98 %) | Δ Mittel |
|---|---:|---:|---:|---:|---:|---:|
| `q4u32` (Grid) | 0,045738 | 0,6340 | 34 | — | — | — |
| `q4u32w` (Fenster, ohne C) | 0,025383 | 0,3498 | 14 | 0 | 0 | 0 |
| `q4u32w-c` (cwe-4k-Tabelle, out-of-corpus) | 0,025409 | 0,3422 | 14 | −0,173859 | +0,003542 | +0,000026 |
| **`q4u32w-cv1` (v1-Tabelle, text-passend)** | **0,021861** | **0,2980** | **12** | **−0,292193** | **+0,002315** | **−0,003523** |

**H5 nach der registrierten Regel: FAIL.** Der Massenpreis verschwindet nicht, er sinkt nur von
+0,003542 auf +0,002315 (−35 %). Der Tail-Gewinn **wächst** von −0,173859 auf −0,292193 (+68 %).

**Der entscheidende Unterschied ist trotzdem sichtbar:** mit der passenden Tabelle ist der Hebel
**netto positiv** — das Mittel sinkt um 0,003523 nats (0,025383 → 0,021861, **−13,9 %**) und der p99
sinkt von 0,3498 auf 0,2980 (**−14,8 %**), mit der fremden Tabelle ist er flach (+0,000026, p99
0,3422). Der Tail-Anteil überwiegt den Massenpreis also nur mit einer zum Text passenden Tabelle.

**Einschränkung, die beim Lesen nicht wegbleibt:** die v1-Tabelle ist **in-sample** (sie ist aus genau
den Zellen gebaut, die dann bewertet werden); die cwe-4k-Tabelle ist out-of-corpus. Der Vergleich
mischt deshalb zwei Effekte — den echten Mismatch-Effekt und die In-Sample-Optimierung. Wie gross der
In-Sample-Anteil ist, muss der 128K-Arm zeigen, dessen Tabelle aus den ersten 4.095 Zellen des
128K-Textes stammt (`center-table-t1slice.bin`, in-sample nur für diesen Anfang, out-of-sample für die
restlichen 127.000 Zellen).

### Wie corpusabhängig ist die Tabelle? (ohne Tor)

Vergleich der cwe-4k- mit der v1-Tabelle je Layer und beider Block-MSE auf dem 128K-Slice:

| | Cosine cwe-4k ↔ v1 (je Layer) | \|m\| 4k → v1 | Block-MSE auf dem 128K-Slice (4k-Tabelle) | (v1-Tabelle) |
|---|---:|---|---:|---:|
| **K** | **0,387** (0,146–0,634) | 15,7–22,4 → 9,5–20,6 | **−18,9 bis −41,8 %** | **+0,6 bis +13,3 %** |
| **V** | **0,878** (0,605–0,966) | 6,3–19,6 → 5,1–18,5 | **−34,8 bis −78,7 %** | **−13,4 bis −73,7 %** |

**Das ist der eigentliche Befund:** der **K**-Mittelwert ist **textspezifisch** (zwischen dem
synthetischen RULER-Text und natürlichem Text nur 0,387 Cosine; die v1-K-Offsets passen sogar nicht
zum 128K-Text, sie verschlechtern dessen Block-MSE), der **V**-Mittelwert ist dagegen nahezu
**universell** (0,878). Die cwe-4k-Tabelle passt zum 128K-Text so gut (0,972), weil beide aus derselben
Generator-Familie stammen.

Für den Hebel heisst das: der K-Teil der Kalibrierung ist ohne laufzeitbezogene Tabelle nicht
übertragbar, der V-Teil schon. Und der V-Teil ist genau der, der im Modell_output keine Rolle
spielt (sein Offset wird vom Add-back exakt herausgenommen) — er hilft nur dem Quantisierer. Das ist
der zweite Grund, warum der Hebel am Ende nicht ankommt.

## 8. Engine-Wechsel vor `t2`, vor dem Lauf festgehalten (29.11.2026)

§1 nennt als Engine `3f3a336a…`. Dieses Binary liegt nicht mehr auf der Platte; `config.json`
zeigt auf den aktuellen Fork-Build `0C78C809EA8C26DF…` (`terminal/engine/strata.exe`, identisch mit
`build/strata.exe`). Der Unterschied ist der inaktive `STRATA_KV_QSEC`-Forschungshook; keiner der
Arme setzt diese Variable (statische Analyse).

**Gemessene Äquivalenz statt Annahme:** der `q4u32w`-Arm von `v1` wurde mit dem aktuellen Binary
erneut gefahren (gleiche IDs, gleicher Env, `quant_quality.py run --prefill 6144 --topk 64`). Die
neue TSV ist **byte-identisch** mit der aufgezeichneten: beide 5.267.138 B, SHA-256
`38f55a554a018837049f0577b7d225cada5d735b6e0265614cc503ffc936a8a2`. Das ist eine Prüfung auf
diesem kleinen Datensatz, kein Beweis für `t2`; das `t2`-Manifest zeichnet die tatsächlich
verwendete Engine und ihren SHA auf. Die vorregistrierten Regeln H1–H5 bleiben unverändert.

## 9. Ergebnis `t2` (30.11.2026): der zweite 128K-Text

Gelaufen vom 29.11. 19:40 bis 30.11. 01:53, fünf Arme à 131.055 Positionen, nur eine Engine auf der
Karte. Manifest: `Strata-data/bench/2026-11-29-q4u32w-replication/manifest-t2.json` (außerhalb Git),
Engine `terminal/engine/strata.exe` SHA-256 `0c78c809ea8c26df6fc16389e690f3da979c2260e614dc8ebdbf72d559d04911`,
IDs SHA-256 `935092d92cae736761df249137c6330547a3c1400770618dc7953571fa3c1e56`, Kalibriertabelle
SHA-256 `fbbf4a402c39fb07347373b4b3c8089b5181a9bd0a9e9b7667e033f82aeef32e`. TSV-SHA-256: `fp16`
`09aad6d0…`, `q4u32` `1707b693…`, `q4u32w` `e22d2df6…`, `q4u32w-c` `39c204ab…`, `q4u32w-cv1`
`d8d376c2…`. Laufzeit je Arm 4.239–4.551 s (≈ 70–76 min), gesamt ≈ 6 h 13 min (der Voranschlag von
~4,8 h galt für vier Arme). Rohdaten liegen wie immer außerhalb Git.

| Arm | mean KL | KL p99 (`np.quantile`) | Δ Tail (schlechteste 2 %) | Δ Masse (übrige 98 %) | Δ Mittel |
|---|---:|---:|---:|---:|---:|
| `fp16` | Referenz | — | — | — | — |
| `q4u32` (Grid) | 0,096831 | 2,9450 | — | — | — |
| `q4u32w` (Fenster) | 0,080271 | 2,4140 | 0 | 0 | 0 |
| `q4u32w-c` (cwe-4k-Tabelle) | 0,083820 | 2,5575 | **−0,921769** | **+0,022432** | +0,003549 |
| `q4u32w-cv1` (v1-Tabelle, nur deskriptiv) | 0,085362 | 2,5984 | −0,944854 | +0,024477 | +0,005091 |

**H1 — das Fenster repliziert sich: PASS.** `mean(KL(q4u32w) − KL(q4u32)) = −0,016560`, 95 %
`[−0,020195, −0,012925]`, `t = −8,93` über 131.055 Positionen. Auf `t1` war es −0,0092077
(`t = −5,66`). Damit ist der positive Befund des PRs zum ersten Mal auf einem **zweiten 128K-Text**
bestätigt, nicht nur auf einem zweiten Corpus-Typ (`v1`).

**H2 — der Tail-Befund repliziert sich: PASS.** Mittlerer ΔKL auf den schlechtesten 2 % (n = 2.621,
no-C-KL dort 3,6707): **−0,921769**. **H3 — der Massenpreis repliziert sich: PASS.** Auf den übrigen
98 % (n = 128.434, KL 0,007000): **+0,022432**. Gesamt-Mittel **+0,003549**, C besser in 52,9 % der
Positionen; das gepaarte 95-%-Intervall des Mittels ist `[+0,000188, +0,006910]` — ein klarer
Mittel**verlust** durch C, kein flaches Mittel wie auf `t1`. Nach §2 ist das Datenset insgesamt
**bestätigt** (H1, H2, H3 alle PASS). Das bestätigt das *Muster* der Zentrierung, nicht die
Zentrierung selbst: sie bleibt draußen.

**H4 — p99 je Arm** (berichtet, kein Tor): 2,9450 → 2,4140 → 2,5575. Wie auf `t1` (1,9837 → 2,0186)
und anders als auf `v1` geht der marginale p99 auf 128K durch C **nach oben**. Das Kriterium-Skript
(`tools/kv_criterion.py`, nearest-rank-Quantil und 1 %-Tail statt 2 %) meldet für dieselben TSVs
p99 2,9404 / 2,4140 / 2,5538, Tail −3,35202 und Masse +0,01714. Der Unterschied ist die
Auswertedefinition, nicht ein anderer Lauf.

**H5 mit der `v1`-Tabelle auf `t2`** (`eval-cv1.py`, **ohne Tor** — H5 ist in §6 nur für `v1`
festgelegt): Tail −0,944854, Masse +0,024477, Mittel +0,005091, 95 % `[+0,001656, +0,008527]`,
p99 2,5984. Die aus natürlichem Text gebaute Tabelle überträgt also nicht auf den zweiten
RULER-Text; sie ist dort sogar schlechter als die cwe-4k-Tabelle. Das stützt die Einordnung in §7:
der textpassende Gewinn auf `v1` war in-sample und kein tragfähiger Hebel.

**S2:** die vor dem Lauf festgelegte Prüfung (`docs/bench-results/2026-11-29-kv-criterion/README.md`
§6) galt `q4u32w` gegen `q4u32`. Mit `mean < 0` und oberer 95-%-Grenze `< 0` ist S2 auf dem
unbenutzten Prüfling **bestanden**; S bleibt verworfen. Die Einordnung steht in
`docs/research/KV_MEAN_CALIBRATION_SURVEY.md` §13.

**Grenzen dieses Laufs:** ein Lauf je Arm, 131.055 Positionen, eine Engine und ein Text; die
Kalibriertabelle stammt weiterhin aus cwe-4k, nicht aus `t2`; der `cv1`-Arm hat hier kein Tor.
Alle Zahlen stammen aus den fünf oben verlinkten TSVs und den Skripten `eval-repl.py`, `eval-cv1.py`
und `tools/kv_criterion.py`.
