# Avaliação comparativa

- Partidas por política: **300**
- Rodadas por política: **6000**
- Semente de avaliação: `987654321`
- Pontuação: **vitória +1 · empate 0 · derrota 0**
- A linha de base sorteia o STOP como B-E; a política aprendida usa ε=0.
- Vitória = maior pontuação de palavras, sem empate na liderança.

| Métrica | A aleatório | A aprendido |
|---|---:|---:|
| Vitória única por rodada | 10.00% | 27.28% |
| Empate na liderança por rodada | 28.68% | 21.65% |
| Derrota por rodada | 61.32% | 51.07% |
| Pontos de vitória médios por rodada | +0.100 | +0.273 |
| Pontuação média de palavras de A | 11.540 | 11.191 |
| Frequência de STOP chamado por A | 19.37% | 39.48% |
| Tempo médio de encerramento (s) | 4.155 | 3.599 |
| Partida vencida por A (única) | 15.00% | 76.67% |
| Empate na liderança da partida | 13.33% | 13.33% |
| Pontos de vitória médios por partida | +2.000 | +5.457 |
| Rodadas com todos em zero | 0.23% | 0.25% |
| STOP de A já na primeira decisão | 0.00% | 0.00% |

Vitória, empate e derrota são mutuamente exclusivos e somam 100% por rodada. Empate na liderança dá 0 ponto a todos os líderes.
