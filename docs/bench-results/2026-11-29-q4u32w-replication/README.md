# Zweiter, unabhängiger Datensatz: das Fenster und die Zentrierung (vorregistriert, 2026-11-29)

Zwei positive Befunde stammen bislang aus **einem** 128K-Text (`cwe-128k/t1`):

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
- `run-repl.py`: startet die vier Arme des gewählten Datensatzes, schreibt TSVs, `.seg.json` und ein
  Manifest. `REPL_SET=v1|t2` wählt den Datensatz, `REPL_ONLY=<arm>` setzt einen Arm fort.
- `eval-repl.py`: rechnet H1–H4 aus den vier TSVs.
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
