# Die Mittenkalibrierung des KV: was die Literatur zum per-Kanal-Mittelwert sagt (Stand 2026-11-29)

Recherche zum Stand 2026-11-29, während der 128K-Arm mit der text-passenden Tabelle lief. Fragen:
(1) Was weiss die Literatur über den **per-Kanal-Mittelwert** von K und V **nach** der Rotation? (2) Wird
unser Befund von jemandem **korrigiert**? (3) Wie behandelt die Literatur die **Datenabhängigkeit** der
K-Mittelwerte? (4) Bestätigt die Literatur unseren **V**-Befund?

**Kurzfassung:** Unsere Messung und die Literatur beschreiben **dieselbe Sache**, aber mit
unterschiedlichen Mitteln: unser `C` ist ein **Mittelwert-Versatz** über alle Zellen, die Literatur
arbeitet mit **Bereichsstatistiken** (KIVI/KVQuant: pro Kanal Minimum und Maximum) und mit
**Token-Eingriffen** (Kitty/ZipCache/InsertQuant: die Ausreisser-Token oder -Kanäle behandeln statt
alles zu verschieben). Niemand in der gesichteten Literatur macht einen per-Layer **Mittelwert**-Versatz
**nach** der Rotation, und niemand berichtet den **KL-p99** als Endpunkt — unser Ergebnis ist also in
seiner Art neu, die Zahlen sind es nicht. Die **Datenabhängigkeit** hat die Literatur sauber getrennt:
statisch kalibriert (KIVI, KVQuant, Alignment Collapse 2026) gegen **online** (ZipCache, Kitty) gegen
**Modell-Templates** (InsertQuant); unsere Messung sagt, dass die statische Variante nur *innerhalb*
einer Verteilung trägt (K-Mittelwert zwischen zwei synthetischen Texten: Cosine 0,97; zwischen synthetisch
und natürlichem Text: 0,39). Und unser **V**-Befund ist **bestätigt**: KIVI, KVQuant, SAW-INT4 und Kitty
sagen unabhängig, dass die per-Kanal-Behandlung dem **K**-Teil gehört und dem **V**-Teil nichts bringt.

## 1. Unser Stand (was wir gemessen haben, zum Vergleich)

| Grösse | Wert | Quelle |
|---|---:|---|
| Anteil des Offsets an der Signalgrösse (RMS je Head, Kanalraum) | **56,7 % (K)** / **77,9 % (V)** | `2026-11-28-q4u32w-centering-tail/README.md` §5 |
| Anteil an der Blockweite (rotierter Raum) | 57,7 % (K) / 78,1 % (V) | ebd. |
| Cosine der Offsets: cwe-4k ↔ cwe-128k (gleiche Generator-Familie) | 0,972 (K) / 0,988 (V) | ebd. |
| Cosine der Offsets: cwe-4k ↔ v1 (synthetisch ↔ natürlich) | **0,387 (K)** / **0,878 (V)** | `2026-11-29-q4u32w-replication/README.md` §7 |
| Block-MSE mit einer **Layer-Mittel**-Tabelle statt der per-Layer-Tabelle | **+33,21 % (K)** / **+178,27 % (V)** schlechter (0/12 Layer besser) | `2026-11-28-q4u32w-centering-tail/analysis/shared_vs_per_layer.py` |
| Paar-Cosine der Offsets zwischen den Layern (K) | 0,044 (min −0,127), Rest gegen den Layer-Mittel 94,0 % | ebd. |
| Endeffekt 128K (statische cwe-4k-Tabelle) | Tail −2,32 nats, Masse +0,023 nats, Mittel +0,000026 | `2026-11-28-q4u32w-centering-tail/README.md` §5 |
| Endeffekt v1 (text-passende Tabelle) | Tail −0,292, Masse +0,002315, **Mittel −0,003523**, p99 −14,8 % | `2026-11-29-q4u32w-replication/README.md` §7 |
| Block-MSE mit K vs. mit der passenden Tabelle (128K-Slice) | −31,5 % (K) / −61,6 % (V) | ebd. |

Der **Mechanismus** ist bei uns klar: `fwht` ist linear, also ist `fwht(mean(x)) = mean(fwht(x))` — die
Tabelle im Kanalraum *ist* der rotierte Mittelwert der Zellen, d. h. der wahre Bias der rotierten Zellen.
Der Kanalraum-Versatz **vor** der Rotation und der Versatz **nach** der Rotation sind dieselbe Sache.

## 2. Die Literatur-Landkarte

| Arbeit | Jahr | Was sie mit der per-Kanal-Struktur macht | Datenabhängigkeit | V-Seite |
|---|---|---|---|---|
| **KIVI** (Liu et al., ICML) | 2024 | **K per Kanal, V per Token** (asymmetrisch: Nullpunkt aus dem Minimum, Skala aus der Spanne) | Kalibriersatz (128 Sequenzen) | **V nur per Token** |
| **KVQuant** (Hooper et al., NeurIPS) | 2024 | **K per Kanal** (vor RoPE!), plus sensitivitätsgewichtete nicht-gleichförmige Datentypen pro Layer, plus Dense-and-Sparse pro Vektor | Offline-Kalibriersatz; Online-Update der Skalen als Schwierigkeit benannt | **per Kanal hilft Keys, nicht Values** (App. G) |
| **QuaRot / SpinQuant** (Ashkboos / Liu et al.) | 2024 | Randomisierte Hadamard bzw. gelernte Rotation → outliersfreie Verteilung | rotationsseitig kalibrierfrei | Rotation auf K und V |
| **PrefixQuant** (Chen et al.) | 2024 | **statisch** schlägt dynamisch: feste Sink-Token als Präfix | statisch (Modell) | — |
| **ZipCache** (He et al., NeurIPS) | 2024 | **online** Identifikation der salienten Token pro Layer | **Laufzeit** | Token, nicht Kanal |
| **Kitty** (Xia et al.) | 2025 | **dynamischer Kanal-Präzisionsboost**: Key-Kanäle nach Empfindlichkeit sortieren, wenige in höherer Präzision | **Laufzeit** (leichter Runtime-Pfad) | **nur Key-Kanäle** |
| **RotateKV** (Zandieh et al., IJCAI) | 2025 | outlier-bewusste adaptive Rotationen | kalibriert | Rotation |
| **Massive Spikes are Bias Vectors / InsertQuant** (Chen et al., EMNLP Findings) | 2026 | Spikes sind **vektorielle Bias-Vektoren**; sie werden **geklemmt** und über vorberechnete Template-Vektoren ersetzt | statisch (64 Pile-Sequenzen × 512 Token) | K und V getrennt (Template je Tensor) |
| **The Spike, the Sparse and the Sink** (Sun et al.) | 2026 | Anatomie: massive Aktivierungen = **fast konstante** versteckte Repräsentationen, „implicit parameters" | — | — |
| **Alignment Collapse under KV Cache Quantization** (2026) | 2026 | Diagnose: outlier-getriebene Skalen **beschädigen die Nicht-Outlier-Kanäle** („collaterally damaged") | 20 Kalibrier-Prompts, generalisiert über ungesesehene Prompts/Modelle/Quantisierer | — |
| **SAW-INT4** (Jia et al., 2026) | 2026 | **block-diagonale Hadamard-Rotation** + tokenweise INT4; Hadamard-Rotation allein holt fast alles zurück; **Rotation nur auf K reicht** | Kalibrierung nur für die Hessian-Variante (Query-Statistiken pro Layer) | **V-Rotation bringt nichts** |

## 3. Frage (1): Was macht die Literatur mit dem per-Kanal-**Mittelwert**?

**Gar nichts — sie macht etwas anderes, und das ist die erste Korrektur an unserem Bild.** Die
per-Kanal-Familie (KIVI, KVQuant) quantisiert **asymmetrisch mit Minimum und Maximum**, nicht mit dem
Mittelwert: der Nullpunkt kommt aus dem Kanal-Minimum, die Skala aus der Spanne. Das ist ein
**Bereichsstatistikum**, und er ist robuster als unser Mittelwert, weil er nicht von einem einzigen
Ausreisser-Kanal dominiert wird. Unser eigener Datensatz zeigt genau diese Schieflage: pro Layer ist der
**Median** des Offsets 0,36–0,60 (K) bzw. 0,13–0,40 (V), der **RMS** aber 0,63–0,99 bzw. 0,28–0,86 — die
Verteilung ist schief, also ist der Mittelwert ein schlechter Schätzer des „typischen" Kanals. Die
**ausreisser-bewusste** Familie (Kitty: Key-Kanäle nach Empfindlichkeit sortieren und wenige in höherer
Präzision halten; ZipCache: die auffälligen Token zur Laufzeit; InsertQuant: die Spike-Token klemmen
und ihre Funktion über Template-Vektoren zurückgeben) bestätigt die Diagnose, dass der Störer ein
**Bestandteil einzelner Token/Kanäle** ist — und behandelt ihn dementsprechend **selektiv**, statt alle
Zellen zu verschieben.

**Unsere Konsequenz (aus unseren Zahlen, nicht aus der Literatur):** Wenn man `C` überhaupt macht, dann
per Kanal mit einem **robusten** Statistic (Median oder getrimmtes Mittel) und **ohne** die Ausreisser-
Kanäle — nicht mit dem Mittelwert über alles. Das ist die naheliegende Korrektur an unserem eigenen
Verfahren, und sie ist billig zu testen (Tabelle neu bauen, ein Arm).

**Nur: an unseren Daten ist dieser Hebel nicht existent — der Mittelwert ist nicht ausreisser-getrieben.**
Gemessen am selben Dump (je Layer und Tensor, Median über die Kanäle):

| Variante der Tabelle | Block-MSE K | Verhält zur Mean-Tabelle |
|---|---:|---:|
| keine | — | — |
| **Mittelwert** (unsere Tabelle) | **−32,98 %** | Referenz |
| Median über die Token | −32,68 % | −0,3 % Unterschied |
| getrimmt 10–90 % | −32,93 % | identisch |
| nur der „Excess" (Mean − Median) | **+0,71 %** | schlechter |

Der Grund: `Median|Mean| / Median|Median| = 0,94 … 1,04` je Layer — der Versatz ist ein **echter,
token-konstanter Kanalvektor** (ein Bias, kein Ausreisser); der Median und das getrimmte Mittel liefern
denselben MSE-Gewinn, und die „Excess"-Variante (nur den Ausreisseranteil entfernen) verschlechtert sogar.
Der Statistik-Hebel existiert also nicht. Der Massenpreis kommt nicht aus einem schlechten Schätzer,
sondern daraus, dass **jeder** Versatz **jede** Zelle verschiebt — auch die semantischen. Das ist der Punkt,
an dem die Literatur (nächster Abschnitt) den Hebel anders angeht: **selektiv** statt global.

## 4. Frage (2): Wird unser Befund korrigiert? — Ja, an drei Stellen

**(a) Der Raum, in dem die K-Kanalstruktur entsteht.** KVQuant analysiert die Keys **vor RoPE**
(„quantizing Keys per-channel before RoPE is applied"). Unsere Tabelle entsteht aus den Zellen **nach
RoPE und nach der Hadamard-Rotation** — also in einem Raum, den die Literatur für die per-Kanal-Behandlung
nicht benutzt. Die Bias-Vektor-Arbeit zeigt, warum das zählt: die strukturellen Bias-Anteile liegen in
**Rotations-Stabilitätszonen** (niederfrequente Bänder, kohärente Kanalpaare) und werden gegen RoPE
*aktiv* geschützt — nach der Rotation ist diese Struktur nicht mehr kanalweise sichtbar. Will man die
per-Kanal-Behandlung der Literatur, gehören die Offsets in den **Pre-RoPE**-Key-Raum.

**(b) Was entfernt wird.** Die Literatur entfernt die Störer **selektiv** (ein Token klemmen, einen Kanal
in höherer Präzision halten) und **nicht** als globalen Versatz jeder Zelle. Unser `C` verschiebt **jede**
Zelle — auch die semantischen — um einen Kanal-Konstanten, der nur für die Ausreisser-Zellen gilt. Genau
das ist der Massenpreis, den wir messen: +0,023 nats auf 99 % der Positionen bei 128K, +0,0023 nats auf
v1. Das ist kein Rauschen, das ist der Preis des Werkzeugs.

**(c) Die Endpunkte.** Die genannten Arbeiten berichten Accuracy und (Wiki-)Perplexität, in einem Fall
CSR-Average; **keine** berichtet den **KL-p99** gegen fp16. Unsere T1/T2-Regel (5 % p99-Gewinn, keine
Mittel-Regression) hat in der Literatur keine Entsprechung, und umgekehrt kann keiner ihrer „kein
Vorteil"-Befunde unseren widerlegen. Der Surveys-Befund „die Rotation allein holt fast alles zurück"
(SAW-INT4) gilt für **naives INT4 ohne jede Kalibrierung** — das ist ein anderes (schwächeres) Regime
als unser 4-Bit-Grid mit gefittetem Schritt; die Frage, ob die *zusätzliche* Kalibrierung im Regime
4,5 bit etwas bringt, ist in der Literatur nicht gestellt.

**Nicht korrigiert** wird: die **Ablage** des Versatzes. Wegen der Linearität der Hadamard ist der
Versatz im Kanalraum vor der Rotation *identisch* mit dem Versatz des rotierten Mittelwerts nach der
Rotation; es entsteht keine neue Verzerrung.

## 5. Frage (3): Wie behandelt die Literatur die Datenabhängigkeit der K-Mittelwerte?

Die Literatur kennt genau **drei** Antworten, und sie sind nicht gleichwertig:

1. **Statisch kalibriert** (KIVI: Nullpunkt/Skala pro Kanal aus einem Kalibriersatz; KVQuant:
   sensitivitätsgewichtete Datentypen pro Layer, offline auf einem Kalibriersatz; Alignment Collapse 2026:
   20 Kalibrier-Prompts, generalisiert über ungesesehene Prompts, Modelle und Quantisierer — KIVI
   rettet bis 97,2 % der_alignments). Das ist unsere jetzige Form: eine statische Tabelle.
2. **Online zur Laufzeit** (ZipCache: saliente Token pro Layer werden zur Laufzeit erkannt; Kitty:
   dynamischer Kanal-Präzisionsboost auf dem Key-Cache mit leichtem Runtime-Pfad).
3. **Modell-Templates** (InsertQuant: der Spike ist ein *starrer* Bias-Vektor, "it does not require runtime
   computation" — er wird einmal aus 64 Pile-Sequenzen gewonnen und später wieder eingesetzt).
   Dazwischen liegt der Präfix-Ansatz (PrefixQuant): statisch schlägt dynamisch, weil die Ausreisser an
   *bestimmten Token* hängen.

**Die Versöhnung mit unseren Zahlen:** Die Transfer-Aussagen der Literatur („generalisiert über
ungesehene Prompts") gelten **innerhalb** einer Verteilung. Unsere Messung trennt genau das: der
K-Mittelwert ist zwischen zwei Texten **derselben** Generator-Familie fast identisch (Cosine 0,97), aber
zwischen synthetisch und natürlichem Text weit entfernt (0,39). Der **V**-Mittelwert ist über beide
Corpora hinweg nahezu universell (0,88) — er ist der **statische** Anteil (der Bias-Vektor), während der
K-Anteil zum Teil **inhaltlich** ist und mit dem Text läuft.

**Konsequenz für uns:** Die statische Tabelle trägt genau den statischen Anteil (das V, den
Bias-Vektor-Anteil im K) — und der ist im Modelloutput entweder irrelevant (V, siehe §6) oder der
Text-unabhängige Teil des K. Der **inhaltliche** Anteil des K-Mittelwerts braucht entweder eine
Laufzeit-Schätzung aus den eigenen Zellen der Konversation (der Ansatz, den Kitty/ZipCache fahren, nur
als Mittelwert-Versatz) oder eine Tabelle pro Text (das, was wir auf v1 gemessen haben: Mittel −0,0035
nats, p99 −14,8 %). **Das ist die literature-konforme Antwort auf unsere Datenabhängigkeitsfrage.**

## 6. Frage (4): Bestätigt die Literatur unseren V-Befund? — Ja, vierfach

| Quelle | Aussage |
|---|---|
| **KIVI** (ICML 2024) | „Although value cache has no obvious outlier pattern, we experimentally show that it can only be quantized per-token because it is used to calculate the attention output, which is essentially a value cache mixer." |
| **KVQuant** (NeurIPS 2024, App. G) | „per-channel quantization provides significant accuracy benefits for Keys but not for Values." |
| **SAW-INT4** (2026) | Rotation **nur auf den Key-Cache** ist so gut wie auf beide („BDR-128 (K)" ≈ „BDR-128"). |
| **Kitty** (2025) | Der dynamische Kanal-Boost wird auf den **Key**-Cache angewandt. |

Unsere eigene Messung liefert die **Mechanik** dazu: der V-Offset fällt aus dem Modelloutput **exakt**
heraus (die Aufmerksamkeitsgewichte summieren sich auf 1, das Add-back holt `m_V` exakt wieder heraus), und
der V-Kanal-Mittelwert ist über Corpora hinweg nahezu universell (0,88) — der übertragbare Teil ist
also genau der Teil, der im Modelloutput keine Rolle spielt. Umgekehrt: der **K**-Teil ist der text-
abhängige, und genau dort ist der Hebel am Ende auch wirksam — nur eben als **Tail-Gewinn gegen
Massenpreis**, nicht als freier Gewinn.

## 7. Was daraus für unseren Entwurf folgt

| Option | Erwartung | Kosten |
|---|---|---|
| **(a) Nichts** (Zustand des PRs) | der Hebel bleibt bei 128K mit statischer Tabelle null | 0 |
| **(b) Statische Tabelle, nur K** (V weglassen) | ~0: der V-Teil ist im Output irrelevant (V-Befund bestätigt) | klein |
| **(c) Robustes C**: per Kanal Median/getrimmtes Mittel statt Mittelwert, Ausreisser-Kanäle ausgenommen | **gemessen: kein Unterschied** (Median −32,68 % vs. Mean −32,98 % Block-MSE; der Versatz ist token-konstant, kein Ausreisser) — **gestrichen** | — |
| **(d) Laufzeit-Offsets** aus den Zellen der eigenen Konversation | der text-abhängige K-Anteil wird passend | zwei Durchgänge über den ersten Prompt-Chunk, Snapshot-Format (+32), Produktarbeit — **und §9 sagt: die Systems-Literatur rät davon ab** |
| **(e) Token-/Kanal-Eingriff** (Kitty/ZipCache/InsertQuant) | der Störer wird selektiv statt global behandelt — die literaturkonforme Richtung | deutliche Engine-Arbeit; unsere Fenster-Decodierung ist schon eine Näherung davon |
| **(f) Query-seitige Anpassung** (ReadKV, SAW-INT4-Hessian) | der Fehler wird **nicht** durch Verschieben, sondern durch **Formen** geformt: weg von den query-empfindlichen Richtungen (`M_ℓ = E[q qᵀ]` je Layer) bzw. die Leseseite adaptiv (ReadKV: „makes scalar reconstruction depth a query-time access decision while leaving the stored record unchanged") | die gespeicherten Werte bleiben request-unabhängig → das Determinismus-Invariant (§9) bleibt intakt; Kosten: eine Rotation je Layer (offline) bzw. eine Leselogik |

Die Reihenfolge ändert sich damit: **(e) und (f) sind die literaturkonformen Kandidaten**, (c) ist gemessen
tot, (d) ist durch §9 belastet.

## 8. Grenzen dieser Recherche

- Wir haben die Volltexte über eine Stichwortsuche gelesen (Abstract plus die Abschnitte, die unsere
  Stichworte zogen), nicht die Experimente nachgerechnet. Die **Zahlen der Literatur sind die der
  Literatur**; die **Zahlen in §1 sind unsere** und mit den Bench-READMEs verlinkt.
- Die Liste ist nicht vollständig: gesucht wurde 2024–2026 nach KV-Quantisierung, Rotationen und
  massiven Aktivierungen; die Familien „Alignment Collapse" und „SAW-INT4" (beide 2026) zeigen, dass das
  Thema gerade aktiv ist.
- **Keine** der gesichteten Arbeiten macht einen per-Layer **Mittelwert**-Versatz **nach** der Rotation
  und **keine** berichtet den KL-p99 als Endpunkt. Unser Verfahren und unser Endpunkt sind damit nach
  diesem Survey nicht abgedeckt — das ist eine Lücke, kein Widerspruch.
- Die Reconciliation in §5 (statisch vs. online) ist eine **Deutung** zweier Messreihen (unsere
  Corpus-Cosinus, die Transfer-Aussagen der Literatur); sie ist eine Hypothese, kein Beweis.
- §9 ist eine **Lektüre** der Systems-Kritik, keine eigene Messung: wir haben die dort genannten
  Kosten nicht nachgemessen.

## 9. Die Runtime-Varianten (ZipCache, Kitty) im Systems-Blick — warum sie problematisch sind

Unsere Option (d) und die beiden Vorbilder (ZipCache: saliente Token **online**; Kitty: dynamischer
Kanal-Präzisionsboost **online**) rechnen zur Laufzeit **über Token hinweg** — also über Blöcke hinweg, die im
Paged-Layout nicht zusammenhängen. Dagegen stehen drei Einwände aus der Systems-Literatur:

**(1) Das Layout.** SAW-INT4 (2026) nennt die per-Kanal-Skalen explizit als Bruch mit dem Paged-Layout:
„Because tokens span non-contiguous blocks, computing shared scaling factors across channels … requires
highly inefficient cross-block memory access", und zieht daraus das „Token-Wise Imperative": tokenweise
Quantisierung „avoids cross-block dependencies, and preserves coalesced memory access patterns. It is the
only paradigm inherently compatible with paged layouts and fused kernels." Ein zur Laufzeit über Blöcke
geschätzter Kanalwert kostet also nicht nur Rechenzeit, sondern **Memory-Traffic quer über die Blöcke** —
in einem Pfad, der bereits bandbreitenlimitierend ist.

**(2) Die Determinismus-Invariante.** Vosti (2026) formalisiert deterministische Inferenz: „requests with
the same prompt and initial sampler state produce bitwise-identical logits at corresponding output positions
across executions", und bindet die gecachten KV-Werte **an ihre Token-Präfixe** („ties cached KV values to
their logical token prefixes"). Eine request-abhängige Statistik verletzt beides: (i) ein unter Request A
quantisierter Präfix ist nicht mehr gleich dem unter Request B neu berechneten Präfix → **Prefix-Caching
liefert andere Werte als ein frischer Prefill**; (ii) derselbe Prompt in anderer Batch-Zusammensetzung
liefert andere Logits. Das ist kein Kostenargument, sondern ein **Invariantenbruch** — und er betrifft genau
die Server, auf denen die Formatwahl entscheidet ist (vLLM, SGLang).

**(3) Die fehlende Wirkung.** Kitty liefert seine Genauigkeit mit „a lightweight runtime pipeline", aber
der End-to-end-Nutzen ist in der Arbeit selbst der kleinste Teil: bei den getesteten Modellen ist der
Genauigkeitsbeitrag der Kanal-Präzisionsboost **kleiner** als der einer reinen Rotation ohne ihn
(SAW-INT4: BDR-128 (K) ≈ BDR-128 (K+V); „more complex methods … provide only marginal additional gains").
Wir messen dasselbe an unserem Codec: der Block-MSE-Gewinn ist gross, der Modellgewinn ist ein
Tail-gegen-Masse-Handel.

**Was daraus folgt:** Option (d) (Laufzeit-Offsets) ist **teuer** (Layout, Invariante) und **nicht** der
Weg, den die Systemeute beschreiten. Die Literatur zieht stattdessen zwei andere Richtungen — siehe §10.

## 10. Was die Literatur stattdessen anbietet (und warum es besser passt)

- **Fehler formen statt Werte verschieben.** SAW-INT4s Hessian-Variante sammelt **Query-Vektoren** und
  bildet je Layer `M_ℓ = (1/N) Σ qᵢ qᵢᵀ`; daraus kommt der sensitive Unterraum, in den der
  Quantisierungsfehler `δk` **nicht** zeigen darf (`L_ℓ = δkᵀ M_ℓ δk`), und die daraus gelernte Rotation
  wird mit der Hadamard composiert. Das ist „runtime application" einer **offline** gelernten, je Layer
  eigenen Rotation — und es verschiebt **nichts**: die gespeicherten Werte bleiben, nur ihre Richtung im
  Fehlerraum ändert sich. Für uns heisst das: statt den Offset zu ziehen (der jeden Wert verschiebt) die
  Rotation so wählen, dass der Fehler **quer** zum sensitiven Unterraum liegt. Das ist mit dem
  Rotations-Frame kompatibel und greift die Datenabhängigkeit **auf der Query-Seite** ab.
- **Die Leseseite adaptiv machen, das Speicherbild nicht.** ReadKV (2026): „ReadKV instead makes scalar
  reconstruction depth a query-time access decision **while leaving the stored record unchanged**." Der
  gespeicherte Record ist request-unabhängig → das Invariant aus §9 bleibt intakt; adaptiert wird, **wie
  viele Bits** ein Skalar beim Lesen bekommt, nicht **wie** er gespeichert wurde.
- **Statisch und selektiv** (Kitty/ZipCache/InsertQuant mit Templates): der Störer wird **selektiv**
  behandelt, die Statistik ist **vorab** bekannt (Kalibriersatz bzw. Modell-Templates) → Layout- und
  Invariantenprobleme entstehen nicht; der Preis ist Produktarbeit (Template-Vektoren, Snapshot-Disziplin
  für „centered states", die unser eigenes Format-Problem reproduzieren).

## 11. (f) gemessen: die Schranke für eine bessere Rotation (29.11.2026)

Der Vorschlag aus §10 (SAW-INT4s Hessian-Variante) wurde **nicht** geraten, sondern gemessen — mit einem
Research-Hook im Engine (Fork, `STRATA_KV_QSEC=<file>`, aus per Default, **nur** in der Research-Distribution):
der Prompt-Pfad sammelt je Layer die **Query-Sekundärmatrix** `Q = E[(Hq)(Hq)ᵀ]` im Frame, in dem der
KV-Cache liegt (nach der Hadamard-Rotation), und schreibt sie aus. Dazu aus dem 4k-Dump die
**Fehlerprofile** `D = diag(var)` des 4-Bit-Writers je Kanal. Die Literatur-Grösse ist
`L_ℓ = δkᵀ M_ℓ δk`, im Erwartungswert `tr(Q D)`; die Frage ist, wie weit eine Rotation davon
wegkommen kann.

| | K | V |
|---|---:|---:|
| Ist-Zustand `tr(Q D)` (die Hadamard) | Referenz | Referenz |
| **billigste** Variante: die beste Kanal-Permutation | **97,7 %** | **95,9 %** |
| **beste** mögliche orthogonale Rotation (von-Neumann-Schranke) | **89,8 %** | **80,1 %** |
| Anisotropie der Query-Energie (max/mean je Kanal) | 1,8–5,3 | 1,8–5,3 |
| Anisotropie des Fehlerprofils (max/mean) | 1,1–1,8 | 1,2–1,8 |

**Der Spielraum ist 10–20 % auf der Grösse, die die Literatur optimiert** — und die billige Variante
(Permutation) holt 2–4 %. Zum Vergleich, wie träge das KL darauf reagiert: die Kalibrierung senkte den
**Block-MSE** um 30–60 % und bewegte das **Mean-KL** um 0,00004 nats auf 0,069493, also um 0,058 % — die
Elastizität `ΔKL/KL ÷ ΔMSE/MSE` ist **0,0013**, die KL bewegt sich also um den Faktor **~780** weniger
als der MSE (zwischen 570 bei reiner K-Betrachtung und 1.080 bei reiner V-Betrachtung). Eine 20-%-
Verbesserung der Fehlerenergie wäre danach rund **0,00002 nats** im Mean-KL: eine Grössenordnung unter der
Auflösung des Paar-Tests (0,00263 nats) und ohne Wirkung auf den p99.

**Dass diese Lücke überhaupt da ist, ist selbst ein Befund, der noch offen steht.** Erste Ordnung sagt
KL ≈ ½·Var_p(δlogits) ∝ Fehlerenergie — dann müsste sich die KL bei 47 % MSE-Änderung um 47 % bewegen,
nicht um 0,06 %. Die plausibelste Erklärung ist, dass die KL vom **Selektionsverhalten** (welche Zellen
der QSA-Indexer liest) dominiert wird und nicht vom Wertfehler der gelesenen Zellen. Solange das nicht
geklärt ist, ist die Extrapolation von der Kalibrierung auf eine Rotation eine Annahme, keine Messung.

**Damit ist (f) ein Gegenbeweis, kein Unentschieden:** die Hadamard-Rotation ist für unseren Codec bereits
nahe an der theoretisch erreichbaren Grenze, und die Literatur selbst misst die gelernte Query-Rotation
**schlechter** als die reine Hadamard (SAW-INT4, Tabelle 2: „Hessian+BDR-128" 65,52 gegen „BDR-128"
73,11 auf Qwen3-4B; auf Llama-2-70B 65,22 gegen 68,84). Eine eigene Implementierung hinter einem
Compiler-Define hätte also nichts zu zeigen.

**Der Drift-Einwand ist gemessen und entfällt** (29.11.2026): vier Slices des 128K-Textes (Offset 0,
32.768, 65.536, 126.976), je mit eigenem KV-Dump und eigener Query-Sekundärmatrix, auf demselben Binary:

| | Ergebnis |
|---|---|
| Fehlerprofil `D` zwischen den vier Slices (Cosine, je Layer und Tensor) | **min 0,986** |
| Query-Energie-Profil zwischen den Slices (Cosine der Diagonalen) | **min 0,986** |
| Fehlerprofil `D`, 128K-Slice gegen cwe-4k | **0,998** (min 0,977) |
| Fehlerprofil `D`, 128K-Slice gegen v1 (natürlicher Text) | **0,994** (min 0,983) |
| Permutations-Schranke je Slice | 97,1 % (Spanne 93,0–99,2 %) |
| von-Neumann-Schranke je Slice | 86,3 % (Spanne 69,3–95,0 %) |

Das Fehlerprofil **driftet nicht** — weder über den Kontext noch über den Text. Die Schranke ist damit kein
Artefakt der 4.095 Zellen; ihre Spanne (69–95 %) ist Schicht-zu-Schicht-Streuung, kein Drift. Der
Gegenbefund dazu ist interessant und wichtig: der **Offset** ist textspezifisch (Cosine 0,39 zwischen
Corpora, Abschnitt §5/§7), das **Fehlerprofil** ist universell. Was über Texte stabil ist, ist also der
Fehler; was mit dem Text läuft, ist der Mittelwert.

**Grenzen dieser Schranke:** (i) sie hält das Fehlerprofil `D` **fest**, obwohl eine andere Rotation es
verändert (die Änderung ist zweiter Ordnung und in beide Richtungen möglich); (ii) `tr(Q D)` ist die
Logit-Fehler-Energie im Erwartungswert, nicht die KL — und auch **nicht** der p99: der ist bei uns
kalibrierungsweise kein Endpunkt (G1, `2026-10-28-g1-features/README.md`), das gepaarte Tail-Mittel
ist nur ein Steuerungssignal (§13); (iii) die
Elastizitäts-Extrapolation von §3 stammt von einer anderen Art von Störung (ein Versatz, keine Rotation).

## 12. Daves Antwort auf die MSE-gegen-KL-Mail (29.11.2026)

Die Antwort liegt als Mail vor und ist **eine persönliche Einschätzung, keine Messung von uns und
keine von uns geprüfte Literatur**. Was sie trägt und was nicht, steht hier getrennt. Der Mailtext
selbst liegt unter `docs/research/MSE_KL_Phenomenon.md`.

| Daves Punkt | Standing in unserem Baum |
|---|---|
| Die erste Ordnung `KL ≈ ½ Var_p(δ)` gilt nicht, wenn die Störung diskontinuierlich ist — der Indexer kann die **Auswahl** kippen | Plausibel, aber bei uns **nicht direkt**: die Selektions-Scores kommen aus den gepoolten Indexer-Keys und `q_idx`, **nicht** aus den quantisierten K/V-Werten (`engine/include/strata/kernels/qsa.hpp:256-271`; statische Analyse). Ein Same-Layer-Weg „KV-Fehler → andere Selektion" existiert damit nicht; über den Hidden State früherer Schichten ist er **indirekt** möglich (siehe `BEYOND_KL_QUANT_FIDELITY_ASSESSMENT.md` §2.2). Gemessen ist ein Support-Flip **nicht**. |
| KL ist eine Erwartung über typische Fälle; ein Tail-Gewinn verschwindet im Mittel | Deckt sich mit unserer gemessenen Mittelwertverdünnung (schlimmste 1 % tragen 70,9–85,5 % der KL-Summe) und mit unserem Tail/Masse-Split. Kein neuer Befund, aber die richtige Lesart des flachen Mittels. |
| Fehlerkompensation über die 64 Zellen, Softmax-Invarianz, exakte jüngste Zellen | Entspricht unseren Hypothesen 3 und 4; die Invarianz haben wir analytisch geprüft. |
| „die Masse zahlt, weil C die bereits exakt gespeicherten Scores minimal verschiebt" | **So nicht haltbar** (statische Analyse): `C` wird vor der Rotation auf **alle** K/V-Zeilen angewandt, auch auf die exakten Fensterzellen (`engine/src/core/layer.cpp:1507-1564`); der K-Versatz ist pro Kopf konstant und fällt aus der Softmax heraus, der V-Versatz wird am Output exakt addiert (`layer.cpp:1635-1637`, `engine/src/kernels/cuda/kv_q4.cu:473-496`). Der Massenpreis bleibt ein Effekt des **Quantisierungsfehlers**, nicht der Score-Verschiebung. |
| „primär KL-p99 oder p99.9" | **Widerspricht unserer Kalibrierung.** p99 besteht die Prüfregel nicht: zertifizierter Verlust `+0,07562`, Intervall berührt die 0; ρ = 0,989. `cvar99` sieht den Verlust, ist als Ranginstrument aber redundant (ρ = 0,982). Quelle: `2026-10-28-g1-features/README.md`. |
| „Top-1/McNemar als Ergänzung" | Als Diagnose ja, als Endpunkt nein: `flip` meldet auf dem Paritätspaar einen Unterschied, `flip_m1` sieht den zertifizierten Verlust nicht (ebd.). |
| „die Literatur sagt …" | Von uns **nicht nachgeprüft**; keine Aussage daraus als Befund übernommen. |

**Was aus der Antwort folgt:** die Kausalfrage ist richtig gestellt, aber der von Dave vermutete
Mechanismus ist bei diesem Modell nicht direkt möglich, und sein vorgeschlagener Endpunkt p99 ist
bei uns kalibrierungsweise widerlegt. Deshalb wird die Antwort nicht übernommen, sondern in zwei
Teile zerlegt: ein **Kriterium** (§13) und einen **Mechanismustest** (§14).

## 13. Das Kriterium: erstes Live-Resultat, Regel verworfen, Revision nötig

Das vorregistrierte Kriterium **S** (`docs/bench-results/2026-11-29-kv-criterion/README.md`) sollte
„Tail gewinnen, Masse halten": `tail < 0` mit Obergrenze unter 0 **und** Massenpreis höchstens
+0,0010 nats. Die vier eingefrorenen G1-Kalibrierungspaare konnten **nicht nachgerechnet werden** —
ihre Roh-TSVs sind von der Platte verschwunden, nur die gepinnten Zahlen stehen im Fixture. Stattdessen
wurde S auf sechs vorhandene Paare mit bekanntem Ausgang angewendet (`pairs.json`, Script
`tools/kv_criterion.py`):

| Paar | mean ΔKL | tail (1 %) | Masse | S-Entscheid | Bekannte Wahrheit |
|---|---:|---:|---:|---|---|
| 128K Fenster gegen Grid | **−0,00921** | −2,71975 | +0,01818 | **abgelehnt** | der positive Befund des PRs |
| 128K C gegen kein C | −0,00004 | −2,32230 | +0,02342 | abgelehnt | richtig (Mittel flach) |
| 128K C, text-passende Tabelle | +0,00049 | −2,25101 | +0,02324 | abgelehnt | richtig |
| v1 Fenster gegen Grid | **−0,02036** | −0,88738 | −0,01159 | angenommen | richtig |
| v1 C, fremde Tabelle | +0,00003 | −0,21005 | +0,00215 | abgelehnt | richtig (Mittel flach) |
| v1 C, passende Tabelle | −0,00352 | −0,53182 | +0,00182 | abgelehnt | richtig (Intervall [−0,01041, +0,00336], nicht auflösbar) |
| t2 128K Fenster gegen Grid | **−0,01656** | −3,35202 | +0,01714 | abgelehnt | unbenutzter Prüfling für S2: bestanden |

**S ist damit als Tor verworfen.** Die absolute Massen-Schwelle lehnt genau den Hebel ab, den der PR
trägt: das Fenster zahlt +0,018 nats in den 99 %, gewinnt aber −2,72 nats im Tail und damit
netto −0,0092 nats im gepaarten Mittel (95 % [−0,01240, −0,00602]). Ein „kein Regress in der Masse"
als Tor ist für einen Tail-Hebel die falsche Bedingung; es war für die Zentrierung formuliert, deren
Mittel flach war.

**Eine zweite Einschränkung des Tail-Mittels (§15, mit unseren Zahlen nachgerechnet):** die
Auswahl der schlechtesten 1 % nach KL_B ist anfällig für Regression zur Mitte. Auf dem 128K-C-Paar
ist ρ(KL_A, KL_B) = 0,5678 bei fast gleichen Varianzen (0,9902); die Regression sagt für die
ausgewählten Positionen 3,1497 nats unter C vor, gemessen sind 3,1723 — der grösste Teil des
„Tail-Gewinns" ist damit durch die Auswahl selbst erklärt, während der marginale p99 steigt und
das Mittel flach bleibt. Ein Tail-Mittel nach KL_B ist deshalb **beschreibend, kein kausaler
Qualitätsgewinn**; genau deshalb bleibt es in S2 unter dem G1-validierten Mittel-Gate.

**Revision S2 (post hoc aus diesen sechs Paaren, am 30.11.2026 geprüft):** das G1-validierte
**gepaarte Mittel mit 95-%-Intervall bleibt das Tor** (`mean < 0`, obere Grenze < 0); der
**Tail-Mittelwert wird zum Steuerungssignal**, nicht zum Tor; Masse, p99 und Top-1-Flips werden
mitgeliefert, ohne Tor. Mit S2 entscheiden die sechs Paare richtig: Fenster 128K und v1 angenommen,
alle vier C-Arme abgelehnt — bei keinem liegt die Obergrenze des Mittels unter 0 (zwei flach, zwei
mit breiterem Intervall). S2 ist **nach** diesen Daten formuliert worden und brauchte einen
**unbenutzten** Prüfling. Der vor dem Lauf festgelegte zweite 128K-Text `cwe-128k/t2` ist gelaufen
(`2026-11-29-q4u32w-replication/README.md` §9): `q4u32w − q4u32` gibt `mean = −0,016560`,
95 % `[−0,020195, −0,012925]`, also ein klares Tor-Bestehen; das Tail-Mittel `−3,35202` bleibt
Steuerung, die Masse zahlt `+0,01714`. **S2 ist damit bestanden und als Auswerteregel übernommen**,
nicht als Ersatz für T1/T2 oder H1–H5 und nicht als Default-Änderung. Ein Prüfling ist eine Prüfung,
keine Mehrfachvalidierung. S bleibt verworfen: auch auf `t2` scheitert es an der Massen-Schwelle.

**Für die Steuerung bedeutet das:** der Block-MSE und `tr(Q·D)` bleiben Diagnosen, nie Endpunkte
(780× Elastizität, §11). Mittlere KL entscheidet, das marginale ES sagt *wo* gewonnen wird, und ein
Tail-Gewinn bei unauflösbarem Mittel führt nicht zum Einbau, sondern zur nächsten Frage — nach
Selektivität (§7, Option e) oder nach dem Mechanismustest (§14).

**Update (01.12.2026):** das Tail-Mittel als Steuerungssignal ist durch das **marginale ES99/ES99.9**
ersetzt (eigener Tail je Arm), gemessen in `docs/bench-results/2026-12-01-kv-es/`. Das bedingte
Tail-Mittel (Tail nach KL_B ausgewählt) zeigt Gewinne von −0,34 bis −2,32 nats, wo das marginale ES
flach oder *schlechter* ist — es übertreibt selbst beim Fenster (−2,72 gegen marginales ΔES99
−0,53) und darf nicht steuern. Damit ist die Regressions-Erklärung aus §15 auch mit der
„eigener Tail je Arm"-Definition bestätigt. Das Tor bleibt das gepaarte Mittel: ES99 ist ranggleich
zu mean (τ = 1,000 in allen vier Inventaren) und als Steuergröße redundant, ES99.9 löst bei 128K
ab ~0,5 nats auf, bei 5.000 Positionen gar nicht. Die kanonische Kurzfassung mit allen Zahlen:
`docs/research/KV_TAIL_SEVERITY_FINDING.md`.

## 14. Der Mechanismustest: erst messen, dann freeze

Dave schlägt vor, die Auswahl am fp16-Lauf festzunageln und nur die Werte zu quantisieren. Das ist
der richtige Gedanke, aber im Baum ist er **nicht implementiert** (statische Analyse: es gibt
Dump-Hooks, aber keinen Replay-Hook). Deshalb zweistufig:

**M0 — kippt die Auswahl überhaupt? (billig, kein Kernel).** Der Engine hat bereits
`STRATA_QSA_SELECT_DUMP` im Window-/Verify-Pfad (`engine/src/core/verify.cpp:60-121`, `:3107-3146`)
und `STRATA_QSA_DUMP` im Prompt-Pfad (`engine/src/prefill/prefill.cpp:5657-5682`). Dieselben Ids
werden in `fp16` und `q4u32w` (und `q4u32w±C`) gedumpt und positionsweise verglichen.
Vorab festgelegt: M0 ist **positiv**, wenn die Selektionsmenge in mindestens 1 % der Positionen
nicht mehr identisch ist **und** die Änderungsrate (Positionen mit anderer Selektionsmenge) im
schlechtesten 1 % der KL mindestens doppelt so hoch ist wie in den übrigen 99 %. Ist M0 negativ,
ist die Selektions-Hypothese für diesen Codec zurückgewiesen und der Weg führt über
Wertfehler/Selektivität, nicht über den Indexer.

**M1 — nur bei positivem M0: Selektion fixieren.** Dafür müsste `sel_` nach dem Top-k in
`verify.cpp:2173-2190` und `m.sel_ids` in `prefill.cpp:5421-5427` und `:9522-9528` aus einer
aufgezeichneten fp16-Sequenz überschrieben werden; wegen CUDA-Graph-Capture braucht das dieselbe
geräteseitige Ablage wie der bestehende Dump (`verify.cpp:77-82`, `:3107-3121`). Der Vergleich
ist `(fp16-Auswahl + fp16-Werte)` gegen `(fp16-Auswahl + quantisierte Werte)`, sonst wird der Kanal
nicht isoliert. **Zwei konkurrierende Vorhersagen, vorab notiert:** Daves Erwartung ist eine
KL-Bewegung in der Größenordnung von 10–20 % von 0,069 (0,007–0,014 nats), unsere Elastizität
aus §11 sagt ~0,00002 nats, also unter der Auflösung 0,00263. Bleibt der Tail-Gewinn unter fixierter
Auswahl erhalten, ist auch die erweiterte Hypothese falsifiziert; die Ursache läge dann in
V-Kompensation oder in der Gewichtung, nicht im Support.

**Stand:** M0 **nicht gelaufen**, M1 **nicht implementiert**. Beide Absätze sind Protokoll, kein
Ergebnis. Die Preise sind geschätzt: M0 zwei kurze Dump-Läufe, M1 ein Build plus zwei Läufe.

Gerd empfiehlt denselben Oracle-Test (§15) und schlägt das 2×2-Design
`(fp16-Auswahl, quantisierte Auswahl) × (ohne C, mit C)` vor. Das erweitert M1 um die
C-Arme und ist als Variante des Protokolls notiert, nicht als zusätzliches Tor. **Vor** einem
Freeze bleibt M0: die Selektions-IDs werden gedumpt und verglichen (Jaccard-Overlap); kostet
keinen Kernel. Sein Vorschlag „Top-68/72 als Puffer" und die gewichtete Schritt-Anpassung sind
nicht geprüft und kommen nicht in diesen PR.

## 15. Gerds Analyse (PDF, 29.11.2026): externe Einschätzung, teils nachgerechnet

Das PDF `Kollege-Gerds-KV-Cache-Quantisierungsanalyse.pdf` ist ein **Google-Gemini-Transcript**,
das Gerd uns weitergegeben hat (URL im PDF, 29.11.26 19:37). Es ist **externe Analyse**: kein
eigener Lauf, keine von uns geprüfte Literatur, und der beigefügte C++-Code ist ein Entwurf
(an der gezeigten Stelle fehlt ein Semikolon) — er wird nicht übernommen. Was daraus trägt:

| Gerds Punkt | Standing in unserem Baum |
|---|---|
| 79,1 % der mittleren KL kommen aus dem schlechtesten 1 % | Stimmt mit unseren TSVs: 0,01 × 5,494563 / 0,069493 = 79,1 %. Passt zu den 70,9–85,5 %, die wir schon gemessen haben (`2026-10-25-e4-error-shape/`). |
| Tail/Masse-Split ist **Regression zur Mitte** bei annähernd gleicher marginaler Verteilung; die Sortierung nach „ohne C" wählt genau die Positionen, die unter „mit C" zurückfallen | **Mit unseren Zahlen nachgerechnet** (Offline-Arithmetik auf den 128K-TSVs, kein neuer Lauf): ρ(KL_A, KL_B) = 0,5678, corr(ΔKL, KL_B) = −0,4690, Varianzverhältnis 0,9902. Vorhersage für die mit-C-KL auf dem schlechtesten 1 %: 3,1497; gemessen 3,1723 (Residuum +0,0225, 0,7 %). Vorhersage für die übrigen 99 %: 0,038161; gemessen 0,038101. Die Erklärung ist quantitativ konsistent. Der marginale p99 steigt trotzdem (1,9837 → 2,0186), der Mittelwert bleibt flach: C bringt damit **keinen** nachweisbaren Netto-Gewinn. Für unser Kriterium heisst das: ein Tail-Mittel, das nach KL_B auswählt, ist ein **beschreibendes** Signal und kein kausaler Qualitätsgewinn (§13, S2). |
| ~1 % Boundary-Flips an Rang 64/65 liefern ~80 % der KL | **Ungeprüft.** Unsere statische Analyse (`qsa.hpp:256-271`) sagt, dass die Selektions-Scores aus gepoolten Indexer-Keys und `q_idx` kommen, nicht aus den quantisierten K/V-Werten; ein direkter Weg „KV-Fehler → Flip" existiert in derselben Schicht nicht. Ein indirekter Weg über frühere Schichten ist möglich. Gemessen ist ein Flip nicht — deshalb M0 in §14. |
| „Top-64"-Blöcke, Jaccard-Overlap `/64` | **Falsche Geometrie für dieses Modell** (statische Analyse): die Auswahl hat `idx_top_k = 2048`, `idx_block = 4`, also Breite 2051 Zellen (`geometry.hpp:45-46`, `qsa.hpp:131-140`). Unsere 64 sind die exakten Sink-Zellen des Fensters, nicht die Anzahl der ausgewählten Blöcke. Ein Jaccard-Overlap müsste über 2051, nicht über 64 normalisiert werden. |
| Primär marginale KL-p99/p99.9 und CVaR99 | Wie bei Dave: p99 **fällt bei uns durch die G1-Prüfregel** (zertifizierter Verlust +0,07562, Intervall berührt 0; ρ = 0,989); CVaR99 ist als Ranginstrument redundant (ρ = 0,982). Marginale Kennzahlen bleiben im Bericht, aber kein Tor. |
| Top-1-Flip und McNemar als Endpunkt | Wie bei Dave: als Diagnose brauchbar, als Endpunkt durch G1 widerlegt. |
| Oracle-Test, 2×2, und Prüfung, ob der Indexer auf separaten Keys rechnet | Deckungsgleich mit §14; die Indexer-Frage ist durch statische Analyse bereits beantwortet (separate Keys). Der 2×2-Arm mit C ist als Erweiterung notiert. |
| Top-68/72-Puffer, diag(Q)-gewichtetes LSQ, fp8-Deskriptor, Split-Precision, Hysterese | **Vorschläge ohne Messung.** Das gewichtete LSQ berührt die gleiche (query-gewichtete) Fehlerenergie, die wir in §11 mit der Rotationsschranke und der 780×-Elastizität untersucht haben; die konkrete Schritt-Anpassung ist nicht gemessen. Nichts davon ändert den Default oder diesen PR. |

**Was daraus folgt:** die Regressions-erklärung ist der wichtigste Punkt — sie begrenzt, was unser
Tail-Mittel überhaupt bedeutet. Mit dem marginalen ES (eigener Tail je Arm) ist sie am 01.12.2026
nicht nur nachgerechnet, sondern **gemessen**: das bedingte Tail-Mittel zeigt −0,34 bis −2,32 nats
„Gewinn", wo das marginale ES99/ES99.9 flach oder schlechter ist (`docs/bench-results/2026-12-01-kv-es/`).
Der Kausaltest bleibt M0/M1 (§14), jetzt mit Gerds 2×2-Variante
als Option. Alle literatur- oder modellbezogenen Behauptungen aus dem PDF bleiben extern und
unverifiziert; keine davon ist als Befund in den PR übernommen.

## Quellen

- Zirui Liu et al., *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache*, ICML 2024 — https://arxiv.org/abs/2402.02750
- Coleman Hooper et al., *KVQuant*, NeurIPS 2024 — https://arxiv.org/abs/2401.18079
- Mengzhao Chen et al., *PrefixQuant: Static Quantization Beats Dynamic through Prefixed Outliers in LLMs*, 2024 — https://arxiv.org/abs/2311.04987
- Yefei He et al., *ZipCache: Accurate and Efficient KV Cache Quantization with Salient Token Identification*, NeurIPS 2024 — https://arxiv.org/abs/2403.15604
- Haojun Xia et al., *Kitty: Accurate and Efficient 2-bit KV Cache Quantization with Dynamic Channel-wise Precision Boost*, 2025 — https://arxiv.org/abs/2511.18643
- Amir Zandieh et al., *RotateKV*, IJCAI 2025 — https://arxiv.org/abs/2405.06207
- Yung-Chin Chen et al., *Massive Spikes in LLMs are Bias Vectors: Mechanistic Uncovering and Spike-Free Quantization*, EMNLP 2026 Findings — https://arxiv.org/abs/2606.02288
- Shangwen Sun et al., *The Spike, the Sparse and the Sink: Anatomy of Massive Activations and Attention Sinks*, 2026 — https://arxiv.org/abs/2603.05498
- Mingjie Sun et al., *Massive Activations in Large Language Models*, 2024 — https://arxiv.org/abs/2402.17762
- Yongqi An et al., *Systematic Outliers in Large Language Models*, 2025 — https://arxiv.org/abs/2502.06415
- Saleh Ashkboos et al., *QuaRot*, NeurIPS 2024 — https://arxiv.org/abs/2404.00456; Zechun Liu et al., *SpinQuant*, 2024 — https://arxiv.org/abs/2405.16406
- Jinda Jia et al., *SAW-INT4: System-AWare 4-Bit KV-Cache Quantization for Real-World LLM Serving*, 2026 — https://arxiv.org/abs/2604.19157
- *Alignment Collapse Under KV Cache Quantization: Diagnosis and Mitigation*, 2026 — https://arxiv.org/abs/2606.09864
- Jinda Jia et al. (SAW-INT4), *System-AWare 4-Bit KV-Cache Quantization for Real-World LLM Serving*, 2026 — https://arxiv.org/abs/2604.19157
- *Vosti: Specifying, Implementing, and Verifying Deterministic LLM Inference*, 2026 — https://arxiv.org/abs/2609.38981
- *Read What Matters: Query-Adaptive Quantization for KV Caches (ReadKV)*, 2026 — https://arxiv.org/abs/2610.11245
- *Lynx: Progressive Speculative Quantization for accelerating KV Transfer in Long-Context Inference*, 2026 — https://arxiv.org/abs/2607.01831
