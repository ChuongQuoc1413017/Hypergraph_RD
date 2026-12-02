# Surviving mutants (benchmarks/mutation_test.py, 288 mutants, seed 2026)

Killed: 215 of 288 (74.7%). Survivors: 73, classified by inspection of the source line:

## equivalent (39): cannot change any result for valid input (initial guesses of convergent iterations, stopping-rule comparisons, performance thresholds or method switches, symmetric-noise sign, negligible KSG jitter, row sums that are 1 by construction, an equivalent fundamental-matrix shift)

- `HyperRD/analysis/early_warning.py:101 Gt->GtE`
- `HyperRD/analysis/early_warning.py:133 Mult->Div`
- `HyperRD/analysis/early_warning.py:135 Gt->GtE`
- `HyperRD/analysis/early_warning.py:142 Add->Sub`
- `HyperRD/analysis/information.py:108 Mult->Div`
- `HyperRD/analysis/information.py:109 Add->Sub`
- `HyperRD/analysis/information.py:109 Mult->Div`
- `HyperRD/analysis/information.py:110 Add->Sub`
- `HyperRD/analysis/information.py:110 Mult->Div`
- `HyperRD/analysis/information.py:43 Lt->LtE`
- `HyperRD/centrality.py:119 Div->Mult`
- `HyperRD/centrality.py:119 Div->Mult`
- `HyperRD/centrality.py:124 Lt->LtE`
- `HyperRD/centrality.py:124 Sub->Add`
- `HyperRD/centrality.py:124 Sub->Add`
- `HyperRD/centrality.py:144 Div->Mult`
- `HyperRD/centrality.py:149 Lt->LtE`
- `HyperRD/centrality.py:149 Sub->Add`
- `HyperRD/centrality.py:49 LtE->Lt`
- `HyperRD/centrality.py:72 Div->Mult`
- `HyperRD/centrality.py:82 Lt->LtE`
- `HyperRD/centrality.py:82 Sub->Add`
- `HyperRD/dynamics/contagion.py:251 Lt->LtE`
- `HyperRD/dynamics/random_walks.py:135 Mult->Div`
- `HyperRD/dynamics/random_walks.py:135 Sub->Add`
- `HyperRD/dynamics/random_walks.py:46 Gt->GtE`
- `HyperRD/dynamics/random_walks.py:69 Div->Mult`
- `HyperRD/dynamics/random_walks.py:73 Lt->LtE`
- `HyperRD/dynamics/random_walks.py:73 Sub->Add`
- `HyperRD/dynamics/random_walks.py:89 Add->Sub`
- `HyperRD/generators.py:202 Lt->LtE`
- `HyperRD/generators.py:324 LtE->Lt`
- `HyperRD/generators.py:42 Lt->LtE`
- `HyperRD/generators.py:42 Pow->Mult`
- `HyperRD/generators.py:68 Add->Sub`
- `HyperRD/generators.py:70 Gt->GtE`
- `HyperRD/generators.py:90 Gt->GtE`
- `HyperRD/linalg.py:168 LtE->Lt`
- `HyperRD/linalg.py:79 Gt->GtE`

## boundary (18): change behaviour only at an exact boundary value or on degenerate input (window exactly 1, three valid points, zero rates, singleton edges, empty inputs)

- `HyperRD/analysis/early_warning.py:119 Lt->LtE`
- `HyperRD/analysis/early_warning.py:135 Gt->GtE`
- `HyperRD/analysis/early_warning.py:172 Gt->GtE`
- `HyperRD/analysis/early_warning.py:72 LtE->Lt`
- `HyperRD/centrality.py:40 Gt->GtE`
- `HyperRD/centrality.py:56 Gt->GtE`
- `HyperRD/dynamics/contagion.py:193 LtE->Lt`
- `HyperRD/dynamics/contagion.py:194 Gt->GtE`
- `HyperRD/dynamics/contagion.py:378 Mult->Div`
- `HyperRD/dynamics/random_walks.py:114 Gt->GtE`
- `HyperRD/dynamics/random_walks.py:99 Gt->GtE`
- `HyperRD/dynamics/synchronization.py:74 Gt->GtE`
- `HyperRD/generators.py:229 Lt->LtE`
- `HyperRD/generators.py:320 Lt->LtE`
- `HyperRD/generators.py:355 Lt->LtE`
- `HyperRD/generators.py:366 Add->Sub`
- `HyperRD/generators.py:38 LtE->Lt`
- `HyperRD/generators.py:65 Gt->GtE`

## genuine (16): undetected functional changes, mainly in randomized algorithms whose output is tested only statistically

- `HyperRD/analysis/early_warning.py:129 Mult->Div`
- `HyperRD/analysis/early_warning.py:177 Add->Sub`
- `HyperRD/analysis/information.py:114 Eq->NotEq`
- `HyperRD/analysis/information.py:76 Sub->Add`
- `HyperRD/analysis/information.py:78 Add->Sub`
- `HyperRD/analysis/information.py:78 Add->Sub`
- `HyperRD/centrality.py:114 Gt->GtE`
- `HyperRD/centrality.py:68 Lt->LtE`
- `HyperRD/dynamics/contagion.py:359 False->True`
- `HyperRD/dynamics/synchronization.py:104 Mult->Div`
- `HyperRD/dynamics/synchronization.py:147 Div->Mult`
- `HyperRD/generators.py:252 Add->Sub`
- `HyperRD/generators.py:252 Add->Sub`
- `HyperRD/generators.py:252 LtE->Lt`
- `HyperRD/generators.py:259 Mult->Div`
- `HyperRD/generators.py:278 False->True`

Score excluding equivalent mutants: 215 / 249 = 86.3%.
