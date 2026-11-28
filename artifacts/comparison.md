# Comparação das regras de pontuação

- Episódios de treino por variante: **1200**
- Partidas por avaliação: **300**
- Semente de treino: `20240517`
- Semente de avaliação: `987654321`
- Vitória única: +1. Empate na liderança: 0. Derrota: 0 ou −1.
- Avaliação com ε=0; empates de Q resolvidos aleatoriamente.

## Treinamento (últimos 100 episódios)

| Regra | Episódios | Estados Q | Vitória | Empate | Derrota | Pts/rodada | Palavras | STOP de A | Duração |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| vitória +1 · empate 0 · derrota 0 | 1200 | 67/540 | 16.80% | 44.65% | 38.55% | +0.168 | 6.09 | 78.50% | 2.16 s |
| vitória +1 · empate 0 · derrota −1 | 1200 | 32/540 | 1.10% | 97.30% | 1.60% | -0.005 | 0.29 | 99.30% | 0.95 s |

## Avaliação na própria regra

A linha de base é A aleatório, com STOP sorteado como B–E. A política aprendida usa ε=0.

| Regra | Política | Vitória | Empate | Derrota | Pts/rodada | Palavras | STOP | Duração | Partida vencida | Empate de partida |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| vitória +1 · empate 0 · derrota 0 | aleatório | 10.00% | 28.68% | 61.32% | +0.100 | 11.54 | 19.37% | 4.15 s | 15.00% | 13.33% |
| vitória +1 · empate 0 · derrota 0 | aprendido | 27.28% | 21.65% | 51.07% | +0.273 | 11.19 | 39.48% | 3.60 s | 76.67% | 13.33% |
| vitória +1 · empate 0 · derrota −1 | aleatório | 10.00% | 28.68% | 61.32% | -0.513 | 11.54 | 19.37% | 4.15 s | 16.67% | 8.00% |
| vitória +1 · empate 0 · derrota −1 | aprendido | 0.00% | 100.00% | 0.00% | +0.000 | 0.00 | 100.00% | 1.00 s | 0.00% | 100.00% |

## Avaliação cruzada

A mesma política aprendida é executada sob as duas regras. O comportamento de STOP não muda; apenas os pontos terminais são recalculados.

| Política treinada com | Avaliada com | Vitória | Empate | Derrota | Pts/rodada | Palavras | Duração |
|---|---|---:|---:|---:|---:|---:|---:|
| vitória +1 · empate 0 · derrota 0 | vitória +1 · empate 0 · derrota 0 | 27.28% | 21.65% | 51.07% | +0.273 | 11.19 | 3.60 s |
| vitória +1 · empate 0 · derrota 0 | vitória +1 · empate 0 · derrota −1 | 27.28% | 21.65% | 51.07% | -0.238 | 11.19 | 3.60 s |
| vitória +1 · empate 0 · derrota −1 | vitória +1 · empate 0 · derrota 0 | 0.00% | 100.00% | 0.00% | +0.000 | 0.00 | 1.00 s |
| vitória +1 · empate 0 · derrota −1 | vitória +1 · empate 0 · derrota −1 | 0.00% | 100.00% | 0.00% | +0.000 | 0.00 | 1.00 s |

## Leitura dos resultados

- Regra 1/0/0: a política treinada nessa regra venceu 27.28% das rodadas e marcou +0.273 ponto/rodada em média; o aleatório marcou +0.100.
- Regra 1/0/−1: a política treinada nessa regra venceu 0.00% das rodadas, empatou 100.00% e marcou +0.000 ponto/rodada em média.
- A política 1/0/0, quando avaliada sob 1/0/−1, passou de +0.273 para -0.238 ponto/rodada: a mesma taxa de vitória (27.28%) agora é penalizada pelas derrotas.
- A política 1/0/−1, quando avaliada sob 1/0/0, marcou +0.000 ponto/rodada, contra +0.000 na sua própria regra. O comportamento observado foi conservador.

Esses números são resultados observados para as sementes e o orçamento de treino acima. Não há garantia de que uma regra produza política superior em outra métrica ou em outro orçamento de treino.
