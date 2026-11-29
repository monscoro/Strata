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
| **(c) Robustes C**: per Kanal Median/getrimmtes Mittel statt Mittelwert, Ausreisser-Kanäle ausgenommen | der Massenpreis sinkt, der Tail-Gewinn bleibt (Hypothese, **nicht** gemessen) | eine Tabelle, ein Arm |
| **(d) Laufzeit-Offsets** aus den Zellen der eigenen Konversation | der text-abhängige K-Anteil wird passend; literature-konform (Kitty/ZipCache) | zwei Durchgänge über den ersten Prompt-Chunk, Snapshot-Format (+32), Produktarbeit |
| **(e) Token-Eingriff** (Kitty/ZipCache/InsertQuant) | der Störer wird selektiv statt global behandelt | deutliche Engine-Arbeit; unsere Fenster-Decodierung ist schon eine Token-Eingriffs-Näherung |

Die Reihenfolge (c) vor (d) ist nicht kosmetisch: (c) ist eine Tabelle und ein Arm, (d) ist ein Design.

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
