# Die Auswertungs-Skripte der KV-Mittelwert-Recherche

Diese Skripte haben die Zahlen in den Bench-READMEs und in
`docs/research/KV_MEAN_CALIBRATION_SURVEY.md` erzeugt. Sie lesen die Dumps und die
Query-Sekundärmatrizen aus `C:\Users\krone\git\Strata-data\bench\` (nicht im Git) und die
TSVs der Läufe; die Laufskripte (`run-repl.py`, `eval-repl.py`, `run-center.py`) stehen in den
jeweiligen Bench-Ordnern.

| Skript | Erzeugt |
|---|---|
| `layer_center_probe.py` | is a per-layer offset needed? the table vs a shared table, on the dump (the README's section 5) |
| `how_big_is_c.py` | how big is the offset: C/signal and C/block range per layer (README section 5) |
| `table_compare.py` | how corpus-bound is the table: the cwe-4k vs the v1 table (replication README section 7) |
| `robust_stats.py` | the robust-statistic variant of C: mean vs median vs trimmed (replication README section 6b) |
| `hessian_bound.py` | the (f) bound: the permutation and the von-Neumann bound (survey section 11) |
| `drift_probe.py` | does the error profile drift along the context and across texts (survey section 11) |
| `tail_probe.py` | the centering's tail vs mass split on v1 (the first tail probe) |
| `tail_probe2.py` | the same on 128K: quantiles, counts and the worst-position split |
| `eval_128k_tslice.py` | the 128K arm with the text-matched table (centering README section 7) |
| `v1_p99.py` | the v1 arms: mean, p99, tail and mass (replication README section 7) |

Alle Skripte rechnen in NumPy und importieren `tools/kv_center_table.py` für die Hadamard-
Transformation (dieselbe Skala wie im Engine). Die Pfade zu den Dumps/TSVs stehen am Kopf
jedes Skripts und zeigen auf das Bench-Verzeichnis des Rechners.
