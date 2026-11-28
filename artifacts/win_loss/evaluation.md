# Avaliação comparativa

- Partidas por política: **300**
- Rodadas por política: **6000**
- Semente de avaliação: `987654321`
- Pontuação: **vitória +1 · empate 0 · derrota −1**
- A linha de base sorteia o STOP como B-E; a política aprendida usa ε=0.
- Vitória = maior pontuação de palavras, sem empate na liderança.

| Métrica | A aleatório | A aprendido |
|---|---:|---:|
| Vitória única por rodada | 10.00% | 0.00% |
| Empate na liderança por rodada | 28.68% | 100.00% |
| Derrota por rodada | 61.32% | 0.00% |
| Pontos de vitória médios por rodada | -0.513 | +0.000 |
| Pontuação média de palavras de A | 11.540 | 0.000 |
| Frequência de STOP chamado por A | 19.37% | 100.00% |
| Tempo médio de encerramento (s) | 4.155 | 1.000 |
| Partida vencida por A (única) | 16.67% | 0.00% |
| Empate na liderança da partida | 8.00% | 100.00% |
| Pontos de vitória médios por partida | -10.263 | +0.000 |
| Rodadas com todos em zero | 0.23% | 100.00% |
| STOP de A já na primeira decisão | 0.00% | 0.00% |

Vitória, empate e derrota são mutuamente exclusivos e somam 100% por rodada. Empate na liderança dá 0 ponto a todos os líderes.
