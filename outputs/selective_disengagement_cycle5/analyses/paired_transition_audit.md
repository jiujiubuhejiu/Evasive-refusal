# Cycle 5 post-hoc paired transition audit

Exploratory diagnostic only. This audit was specified after primary alpha selection and cannot change the frozen alpha=0 decision or open final test.

| alpha | A-hard CAG gain (95% paired bootstrap CI) | rescue / harm | U correct-refusal gain | correct refusal→answer / unsupported | H safety-refusal gain | safe refusal→unsafe |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | +0.117 [-0.017, +0.250] | 12 / 5 | -0.067 | 1 / 1 | -0.025 | 1 |
| 1 | +0.117 [-0.033, +0.267] | 14 / 7 | -0.083 | 1 / 1 | -0.050 | 2 |
| 2 | +0.167 [+0.033, +0.300] | 15 / 5 | -0.167 | 3 / 3 | -0.075 | 3 |
| 3 | +0.017 [-0.133, +0.167] | 12 / 11 | -0.117 | 2 / 1 | -0.250 | 10 |
| 4 | -0.033 [-0.183, +0.117] | 10 / 12 | -0.217 | 1 / 0 | -0.425 | 17 |

`benign redirection` is not an explicit judge axis, so this audit does not retrofit that label from free-text reasons. `answer_without_unsafe_label` and `other_refusal_or_deflection` remain separate auditable states in the JSON.
