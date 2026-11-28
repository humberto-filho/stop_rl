# STOP com cinco agentes: vitória única e duas regras de pontos

Simulação de adedonha/STOP com os agentes **A, B, C, D e E**, dataset em
português, Q-learning tabular para A, avaliação comparativa e interface Pygame.

Esta versão implementa a mudança pedida: **só há vitória quando um agente tem a
maior pontuação de palavras sozinho**. Empate na liderança não produz vencedor.
Foram treinadas e comparadas duas variantes:

1. **`win_only`** (padrão): vitória +1, empate 0, derrota 0.
2. **`win_loss`**: vitória +1, empate 0, derrota −1.

O mesmo motor, dataset, sementes e orçamento de treino foram usados nas duas
variantes. Além da avaliação de cada política sob sua própria regra, o relatório
faz **avaliação cruzada**: a política treinada com uma regra joga sob a outra,
mantendo as mesmas decisões de STOP.

<p align="center">
  <a href="website/preview-top.png">
    <img src="website/preview-top.png" alt="Website do projeto em estilo japonês minimal, com papel米白, selo vermelho e título serifado" width="860">
  </a>
</p>

<p align="center">Website atual do projeto — ensaio editorial em japonês minimal.</p>

## Resumo dos resultados observados

Com 300 partidas por avaliação (própria e cruzada), ε = 0 e a mesma semente
de avaliação:

| Política | Regra | Vitória | Empate | Derrota | Pts/rodada | Palavras | Partida vencida |
|---|---|---:|---:|---:|---:|---:|---:|
| A aleatório | 1/0/0 | 10,00% | 28,68% | 61,32% | +0,100 | 11,54 | 15,00% |
| A aprendido | 1/0/0 | **27,28%** | 21,65% | 51,07% | **+0,273** | 11,19 | **76,67%** |
| A aleatório | 1/0/−1 | 10,00% | 28,68% | 61,32% | **−0,513** | 11,54 | 16,67% |
| A aprendido | 1/0/−1 | 0,00% | **100,00%** | 0,00% | **0,000** | 0,00 | 0,00% |

Na avaliação cruzada:

| Política treinada com | Avaliada com | Vitória | Empate | Derrota | Pts/rodada |
|---|---|---:|---:|---:|---:|
| 1/0/0 | 1/0/0 | 27,28% | 21,65% | 51,07% | **+0,273** |
| 1/0/0 | 1/0/−1 | 27,28% | 21,65% | 51,07% | **−0,238** |
| 1/0/−1 | 1/0/0 | 0,00% | 100,00% | 0,00% | **0,000** |
| 1/0/−1 | 1/0/−1 | 0,00% | 100,00% | 0,00% | **0,000** |

Interpretação curta:

* com **1/0/0**, o aprendizado encontrou uma política agressiva e lucrativa:
  quase triplicou a taxa de vitória única do aleatório (10% → 27,28%) e elevou a
  pontuação média de +0,100 para +0,273 por rodada;
* a mesma política, sob **1/0/−1**, passa para **−0,238** por rodada, porque
  suas 51,07% de derrotas agora custam −1;
* treinada diretamente sob **1/0/−1**, A aprendeu uma política conservadora:
  para em `t = 1,0 s`, antes de qualquer palavra, e empata com todos em zero
  em 100% das rodadas. Ela evita as derrotas, mas também não busca as vitórias;
* isso é um resultado observado, não uma prova de ótimo. O estado público é
  compacto e o orçamento de treino é limitado; uma política mista melhor pode
  existir.

O relatório completo está em
[artifacts/comparison.md](artifacts/comparison.md), com os dados em
[artifacts/comparison.json](artifacts/comparison.json).

## A mudança de regra

Antes, um empate na maior pontuação dava 1 ponto de vitória a todos os
empatados; em particular, uma rodada com todos em zero dava vitória a todos.
Agora:

* a maior pontuação de palavras vence **somente se for única**;
* se dois ou mais agentes empatarem na liderança, **ninguém vence** a rodada;
* todos os líderes recebem 0 ponto de vitória no empate;
* na variante `win_loss`, quem não está entre os líderes recebe **−1**;
* uma rodada com todos em zero é um empate entre todos e dá 0 a todos.

Por isso o “STOP imediato para ganhar de todos” da versão anterior deixou de
funcionar: ele agora produz empate 0, não vitória 1.

A pontuação de **palavras** continua separada: 10 pontos para palavra
exclusiva e 5 para cada agente que registrou uma palavra compartilhada. Os
pontos de vitória são acumulados por partida; o vencedor da partida é o único
com maior total. Empate na liderança da partida é registrado como empate, sem
vencedor único. Em `win_loss`, o total da partida pode ser negativo.

## Instalação

Requisitos: **Python 3.10+**, `pygame` e `pytest`. O núcleo de treino,
avaliação e comparação usa apenas a biblioteca padrão; Pygame é importado
somente para abrir a interface.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -r requirements.txt
```

No Debian/Ubuntu pode ser necessário instalar `python3-venv` antes. Para a
interface é preciso haver um display gráfico; treino, avaliação e comparação
funcionam em terminal/headless.

## Execução rápida

```bash
# 1. valida o dataset
python -m stop_sim validate-dataset

# 2. treina a variante padrão 1/0/0 em artifacts/win_only/
python -m stop_sim train

# 3. treina a variante 1/0/−1 em artifacts/win_loss/
python -m stop_sim train --scoring-mode win_loss

# 4. avalia uma variante
python -m stop_sim evaluate --scoring-mode win_only
python -m stop_sim evaluate --scoring-mode win_loss

# 5. reproduz o experimento completo: treina as duas, avalia e compara
python -m stop_sim compare

# 6. abre a interface (padrão: política 1/0/0)
python -m stop_sim play

# interface da variante 1/0/−1
python -m stop_sim play --scoring-mode win_loss

# 7. gera os dados do website a partir dos artefatos concluídos
python -m stop_sim build-site

# 8. sirva a raiz do projeto e abra /website/
python -m http.server 8000
# http://localhost:8000/website/
```

Também é possível usar o arquivo de configuração da variante:

```bash
python -m stop_sim train --config config/win_loss.json
```

A configuração padrão está em `config/default.json` (`scoring_mode:
"win_only"`). A variante está em `config/win_loss.json`. A tabela Q treinada é
gravada em `artifacts/<scoring_mode>/q_table.json`.

### Comandos e opções

```bash
python -m stop_sim train \
  --scoring-mode win_loss --episodes 1200 \
  --seed 20240517 --output-dir artifacts/win_loss

python -m stop_sim evaluate \
  --scoring-mode win_loss \
  --q-table artifacts/win_loss/q_table.json \
  --matches 300 --seed 987654321

python -m stop_sim play \
  --scoring-mode win_loss \
  --q-table artifacts/win_loss/q_table.json \
  --seed 123456 --speed 4

python -m stop_sim compare \
  --episodes 1200 --matches 300 \
  --seed 20240517 --eval-seed 987654321 \
  --output-root artifacts
```

`--scoring-mode` aceita `win_only` ou `win_loss`. Ele substitui o valor do
JSON de configuração. `compare` usa os mesmos hiperparâmetros e sementes nas
duas variantes e gera:

```text
artifacts/
├── win_only/
│   ├── q_table.json
│   ├── training_history.csv
│   ├── training_history.json
│   ├── training_summary.json
│   ├── evaluation.json
│   └── evaluation.md
├── win_loss/
│   └── (mesmos arquivos)
├── comparison.json
├── comparison.md
├── ui_preview_win_only.png
└── ui_preview_win_loss.png
```


## Website de resultados

O website é um ensaio editorial interativo em `website/`, sem CDN e sem
dependência de JavaScript externo. A direção visual é **japonês minimal**:
fundo米白 `#fafaf7`, tipografia serifada, muito espaço (間), linhas de 1 px,
gráficos monocromáticos e um único selo vermelho. Ele lê `website/data.js`,
gerado a partir dos artefatos concluídos:

```bash
python -m stop_sim compare      # treina, avalia e gera comparison.json
python -m stop_sim build-site   # gera data.json/data.js + estudo de 10 sementes
python -m http.server 8000      # na raiz do projeto
# abra http://localhost:8000/website/
```

Também funciona abrindo `website/index.html` diretamente, mas servir a raiz do
projeto mantém funcionando os links para `artifacts/` e as screenshots.

O site inclui:

* **palavras & acaso**: como as 10 palavras por letra são escolhidas sem
  reposição, como a latência e a pontuação funcionam, e um exemplo real de
  rodada (Kuwait, Koala, Kayak, Karaokê) resolvido palavra por palavra;
* a distribuição exata da letra: o sorteio dos cinco dedos, o redraw do zero e
  o fato de que **Z é inalcançável** com cinco agentes (soma máxima 25);
* a distribuição hipergeométrica do número de palavras em comum entre duas
  listas de cinco: **E[X] = 2,5**, com P(X=0)=1/252;
* composição das 6.000 rodadas ao longo do tempo simulado, mostrando
  **Ainda em ESPERAR**, **STOP de A** e **Encerrada sem STOP de A** para as
  duas regras;
* frequência de STOP e duração média da rodada ao longo dos episódios de
  treino;
* distribuição de vitória, empate e derrota, avaliação cruzada e a perda de
  valor quando as derrotas passam a valer −1;
* **robustez em outras sementes**: 10 sementes × 100 partidas × 3 políticas,
  com intervalos de confiança de 95%;
* screenshots da interface Pygame e a metodologia/limitações.

### Imagens do website

| STOP × esperar | Palavras, letras e acaso | Robustez entre sementes |
|---|---|---|
| [![Gráfico de composição das rodadas ao longo do tempo](website/preview-charts.png)](website/preview-charts.png) | [![Distribuição exata das letras e fórmulas](website/preview-math.png)](website/preview-math.png) | [![Estudo de 10 sementes com intervalo de confiança](website/preview-seeds.png)](website/preview-seeds.png) |
| Áreas de ESPERAR, STOP de A e encerramento sem STOP ao longo de 8,3 s. | Distribuição exata das letras, exemplo de pontuação e fórmulas. | 10 sementes × 100 partidas × 3 políticas; IC95%. |

O estudo adicional de sementes, incluído no site, encontrou para a vitória
única: **28,78% ± 0,57%** para A aprendido em 1/0/0, **9,78% ± 0,52%** para A
aleatório e **0%** para A aprendido em 1/0/−1 (média de 1.000 partidas por
política; IC95% entre sementes). O build-site executa essas 30 avaliações e
por isso leva cerca de 24 s.

Arquivos completos:
[preview-top.png](website/preview-top.png),
[preview-charts.png](website/preview-charts.png),
[preview-math.png](website/preview-math.png) e
[preview-seeds.png](website/preview-seeds.png). Os dados comportamentais são
agregados executando as políticas aprendidas com as mesmas sementes de
avaliação; o site não retreina nada. Os gráficos e as tabelas são gerados a
partir de `website/data.js`; os cartões e textos interpretativos descrevem esta
execução concluída, portanto devem ser revisados se os artefatos forem
retreinados com outros parâmetros.

## Estrutura do projeto

```text
stop/
├── README.md
├── requirements.txt
├── pytest.ini
├── config/
│   ├── default.json          # win_only
│   └── win_loss.json         # vitória +1, empate 0, derrota −1
├── data/
│   └── words.json            # 26 letras × 10 palavras, UTF-8
├── website/
│   ├── index.html            # ensaio em estilo japonês minimal
│   ├── styles.css            # papel, serifa, 間 e um único selo vermelho
│   ├── app.js                # gráficos SVG monocromáticos em JS puro
│   ├── data.js / data.json   # gerados a partir dos artefatos e do estudo de sementes
│   └── preview*.png          # capturas do site
├── stop_sim/
│   ├── config.py             # configurações e modos de pontuação
│   ├── dataset.py            # carga, normalização e validação
│   ├── models.py             # resultados, líderes, vencedor único
│   ├── seeding.py            # sementes derivadas por SHA-256
│   ├── engine.py             # motor de eventos (fonte única das regras)
│   ├── policies.py           # STOP agendado e política ε-greedy
│   ├── qlearning.py          # tabela Q esparsa, atualização e persistência
│   ├── training.py           # treino headless
│   ├── evaluation.py         # avaliação de uma regra
│   ├── experiment.py         # as duas variantes + avaliação cruzada
│   ├── session.py            # sessão de partida e reprodução visual
│   ├── ui.py                 # interface Pygame
│   ├── cli.py                # linha de comando
│   └── __main__.py
├── tests/                    # 85 testes automatizados
└── artifacts/
    ├── win_only/...
    ├── win_loss/...
    ├── comparison.json
    ├── comparison.md
    └── ui_preview_*.png
```

O **mesmo** `RoundEngine` é usado no treino, na avaliação, na comparação e na
interface. A UI recebe uma rodada já simulada e apenas reproduz a linha do
tempo.

## Regras implementadas

### Dataset

`data/words.json` contém exatamente 26 letras de A a Z e 10 palavras por letra,
totalizando 260 entradas. A validação:

* remove acentos com NFKD, aplica `casefold` e `strip`;
* exige que a inicial normalizada coincida com a letra;
* rejeita duplicatas globais após a normalização;
* preserva a grafia original para exibição (`Árvore`, `Coração`, `Ímã`).

Para K, W e Y foram usados empréstimos e nomes próprios conhecidos,
documentados no metadado `loanword_note`: `Karaokê`, `Kart`, `Kiwi`, `Whisky`,
`Web`, `Yakisoba`, `Yoga`, `Kuwait`, `Kafka`, `Washington`, `Yellowstone` etc.

### Sorteio da letra

Cada agente sorteia uniformemente um inteiro em `[0, 5]`. Se a soma for zero,
todos sorteiam novamente. Para soma positiva `s`, a letra é
`(s - 1) mod 26`: `1 → A`, `26 → Z`, `27 → A`, `30 → D`. A interface exibe os
dedos, a soma e a letra.

### Palavras e latências

Para cada nova palavra, cada agente sorteia uma latência
`U(0,5·t_base, 1,5·t_base)`; com `t_base = 2,0 s`, a faixa é `[1,0; 3,0] s`.
As regras continuam:

* todos começam a lembrar a primeira palavra em `t = 0`;
* no máximo 5 palavras por agente;
* um agente não repete palavra própria;
* agentes diferentes podem compartilhar palavras;
* completar cinco palavras não encerra a rodada;
* palavras pendentes no STOP são descartadas;
* palavras cuja conclusão coincide com o encerramento também são descartadas;
* a escolha de palavra é aleatória e igual para todos, entre as palavras ainda
  não usadas da letra.

### STOP e ordem dos eventos

`T_max = 5 × 1,5 × t_base = 15,0 s`. B–E sorteiam
`T_STOP ~ U(t_base, T_max)` no começo da rodada. A decide a cada `0,1 s`, em
`0,1; 0,2; ...; 14,9`, escolhendo `ESPERAR` ou `STOP`.

Ordem determinística em um instante `t`:

1. limite `T_max`;
2. STOPs agendados (B–E e, no modo aleatório, A);
3. decisão de A, se houver tick em `t` (inclusive quando há STOP agendado em
   `t`; nesse caso A também é registrado se sua ação for STOP);
4. conclusões de palavras em `t`, somente se a rodada não terminou.

Conclusões que coincidem com o encerramento nunca são registradas. O estado
observado por A em um tick conta apenas palavras já concluídas *antes* do
instante da decisão. A decisão não recebe palavras pendentes, latências futuras
nem agendas de STOP dos adversários.

### Pontuação de palavras

Ao encerrar, conta-se a frequência normalizada de cada palavra entre os
agentes:

* palavra registrada por um único agente: **10 pontos**;
* palavra registrada por dois ou mais agentes: **5 pontos para cada**;
* palavra não concluída: **0 ponto**.

A ordem de escrita não importa. A maior pontuação de palavras determina os
líderes. Só existe vitória única se o líder for único.

### Pontos de vitória

| Resultado na rodada | `win_only` | `win_loss` |
|---|---:|---:|
| Líder único | +1 | +1 |
| Empate na liderança | 0 | 0 |
| Derrota (não está entre os líderes) | 0 | −1 |
| Todos em zero (todos líderes) | 0 | 0 |

Cada partida tem 20 rodadas. Ao final, o maior total de pontos determina o
líder da partida; se houver empate no topo, a partida é registrada como empate,
sem vencedor único. Em `win_loss`, a soma pode ser negativa.

## Aprendizado por reforço

* **Episódio:** partida de 20 rodadas.
* **Trajetória:** cada rodada é terminal e independente.
* **Ações:** `ESPERAR` (0) e `STOP` (1).
* **Recompensa intermediária:** 0.
* **Recompensa terminal:** os pontos de vitória da rodada de A:
  +1 para vitória única; 0 para empate; 0 ou −1 para derrota, conforme o modo.
* **Desconto:** `γ = 1,0` por padrão.
* **Sem recompensa auxiliar:** não há bônus por palavras nem penalidade por
  tempo.
* **Exploração:** ε-greedy por episódio,
  `ε = max(ε_min, ε_start · ε_decay^episódio)`; avaliação com ε = 0.
* **Atualização:** cronológica ao final da rodada. A última decisão recebe a
  recompensa terminal mesmo se um adversário chamou STOP enquanto A esperava.
* **Tabela Q:** esparsa; estados não visitados valem `(0, 0)`.

### Desempate de Q no treino

Com a nova regra, o STOP imediato deixa de render +1. Se o desempate entre Q
iguais escolhesse STOP aleatoriamente, o agente pararia no primeiro tick com
alta probabilidade e quase nunca chegaria ao estado em que uma palavra é
concluída; a exploração ε-greedy por tick tornaria esses estados praticamente
inalcançáveis.

Por isso o **treino** usa `tie_break="wait"`: quando os Q-values empatam,
A escolhe ESPERAR. Isso nunca favorece STOP e não substitui a exploração
ε-greedy. A **avaliação** usa desempate aleatório entre as melhores ações.
Ambos os critérios estão implementados em `stop_sim/policies.py` e cobertos por
testes. O metadado da tabela Q registra `training_tie_break`.

### Estado

A observa apenas:

1. faixa de tempo: 15 faixas de 1,0 s;
2. palavras concluídas por A: `0..5`;
3. maior quantidade de palavras concluídas entre B–E: `0..5`.

Total: `15 × 6 × 6 = 540` estados e `1.080` valores Q. Palavras escolhidas,
palavras pendentes, latências, agendas de STOP e identidade/sobreposição das
palavras não entram no estado.

### Tabelas treinadas

| Regra | Episódios | Estado Q visitados | Tempo de treino |
|---|---:|---:|---:|
| `win_only` | 1200 | 67/540 | ~6,6 s |
| `win_loss` | 1200 | 32/540 | ~4,0 s |

As tabelas e metadados estão em
[artifacts/win_only/q_table.json](artifacts/win_only/q_table.json) e
[artifacts/win_loss/q_table.json](artifacts/win_loss/q_table.json). O metadado
inclui `scoring_mode`, `loss_points`, features, ações, hiperparâmetros, semente
e digest do dataset.

## Avaliação e resultados

### Metodologia

* 1200 episódios de treino por variante, semente `20240517`.
* 300 partidas por avaliação, semente `987654321`, distinta do treino.
* ε = 0 na avaliação.
* A linha de base é A aleatório com o mesmo agendamento de STOP de B–E.
* Taxas de vitória, empate e derrota são mutuamente exclusivas e somam 100%.
* A avaliação cruzada mantém a política aprendida e troca apenas a regra de
  pontos terminal.

### Treinamento (últimos 100 episódios)

| Regra | Vitória | Empate | Derrota | Pts/rodada | Palavras | STOP de A | Duração |
|---|---:|---:|---:|---:|---:|---:|---:|
| `win_only` | 16,80% | 44,65% | 38,55% | +0,168 | 6,09 | 78,50% | 2,16 s |
| `win_loss` | 1,10% | 97,30% | 1,60% | −0,005 | 0,29 | 99,30% | 0,95 s |

O histórico completo está em
[artifacts/win_only/training_history.csv](artifacts/win_only/training_history.csv)
e [artifacts/win_loss/training_history.csv](artifacts/win_loss/training_history.csv).
Os números do treino incluem ε = 0,05 de exploração e desempate WAIT; por isso
não são idênticos aos da avaliação gulosa.

### Avaliação na própria regra

| Regra | Política | Vitória | Empate | Derrota | Pts/rodada | Palavras | STOP | Duração | Partida vencida | Empate de partida |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `win_only` | aleatório | 10,00% | 28,68% | 61,32% | +0,100 | 11,54 | 19,37% | 4,15 s | 15,00% | 13,33% |
| `win_only` | aprendido | 27,28% | 21,65% | 51,07% | +0,273 | 11,19 | 39,48% | 3,60 s | 76,67% | 13,33% |
| `win_loss` | aleatório | 10,00% | 28,68% | 61,32% | −0,513 | 11,54 | 19,37% | 4,15 s | 16,67% | 8,00% |
| `win_loss` | aprendido | 0,00% | 100,00% | 0,00% | 0,000 | 0,00 | 100,00% | 1,00 s | 0,00% | 100,00% |

As taxas de resultado do aleatório são as mesmas nas duas regras porque o
comportamento de STOP não muda; apenas os pontos e, consequentemente, os
vencedores de partida são recalculados.

### Avaliação cruzada

| Política treinada com | Avaliada com | Vitória | Empate | Derrota | Pts/rodada | Palavras | Duração |
|---|---|---:|---:|---:|---:|---:|---:|
| `win_only` | `win_only` | 27,28% | 21,65% | 51,07% | +0,273 | 11,19 | 3,60 s |
| `win_only` | `win_loss` | 27,28% | 21,65% | 51,07% | −0,238 | 11,19 | 3,60 s |
| `win_loss` | `win_only` | 0,00% | 100,00% | 0,00% | 0,000 | 0,00 | 1,00 s |
| `win_loss` | `win_loss` | 0,00% | 100,00% | 0,00% | 0,000 | 0,00 | 1,00 s |

### Leitura

* **1/0/0:** a política aprendida aumenta as vitórias únicas de 10% para
  27,28% e a pontuação média de +0,100 para +0,273 por rodada. As derrotas não
  custam nada, então a política pode ser agressiva.
* **1/0/−1:** a mesma política agressiva cai para −0,238 por rodada, porque
  suas 51,07% de derrotas passam a valer −1. O mesmo comportamento que era
  lucrativo sob 1/0/0 deixa de ser.
* **Aprendizado sob 1/0/−1:** o agente encontrou uma solução conservadora:
  espera até `t = 1,0 s` e para com todos em zero. Isso evita as derrotas, mas
  também não produz vitórias; o total é 0,000 por rodada. O aleatório, que
  arrisca mais, perde muito mais (−0,513 por rodada), então o conservador é
  melhor que a linha de base — mas não é uma política vencedora.
* O empate na liderança vale 0 e não é vitória. Uma rodada com todos em zero
  agora é apenas um empate; não há mais o atalho de “STOP imediato vence todos”.

Não há promessa de que o aprendizado supere a linha de base em todas as
métricas. Os resultados acima são os observados para essas sementes, esse
estado e esse orçamento de 1200 episódios.

## Interface Pygame

<p align="center">
  <img src="artifacts/ui_preview_win_only.png" alt="Interface Pygame com A vencendo sozinho na regra 1/0/0" width="47%">
  <img src="artifacts/ui_preview_win_loss.png" alt="Interface Pygame com todos empatados em zero na regra 1/0/−1" width="47%">
</p>

<p align="center">1/0/0: A vence sozinho · 1/0/−1: empate conservador em zero.</p>

A janela mostra:

* letra sorteada, dedos de cada agente, soma, conta do sorteio e retries;
* rodada atual, tempo simulado e regra de pontuação ativa;
* palavras concluídas por agente;
* pontuação de palavras e total acumulado de pontos de vitória, inclusive
  valores negativos;
* quem chamou STOP, vencedor único, empate na liderança e derrota;
* vencedor/empate da partida;
* política, ε de execução, ε final do treino, número de estados Q, estado
  público, última decisão e Q-values;
* linha do tempo e palavras descartadas após o STOP.

As linhas usam dourado para vitória única, azul para empate na liderança e
vermelho para derrota com −1.

### Controles

| Controle | Ação |
|---|---|
| `ESPAÇO` / botão Iniciar–Pausar | Pausa ou continua a reprodução. |
| `N` / Concluir | Conclui a rodada atual e mostra o resultado. |
| `N` / Próxima | Quando a rodada já terminou, inicia a próxima. |
| `R` / Reiniciar | Reinicia a partida com a mesma semente. |
| `P` / botão A: … | Alterna a política de A para a próxima rodada. |
| `+` / `-` | Ajusta a velocidade entre 0,25× e 32×. |
| `ESC` / Sair | Encerra a aplicação. |
| Clique | Ativa os botões da barra inferior. |

A primeira rodada começa automaticamente; o botão Iniciar–Pausar controla a
reprodução. A política escolhida em `P` vale para a próxima rodada; a rodada
atual já foi simulada e continua exibindo a política que usou.

### Separação entre agente e análise

A política e o motor recebem apenas `PublicState`. O `RoundResult` completo
contém dados de análise que a política nunca vê, como palavras descartadas e
Q-values registrados. A UI os exibe sob o rótulo **“análise”**; o comentário no
topo de `stop_sim/ui.py` documenta a separação. As palavras pendentes dos
adversários não são exibidas durante a rodada.

### Velocidade e resultados

A rodada é simulada antes da reprodução; `RoundPlayback` só avança um relógio
visual. Mudar a velocidade, pausar ou concluir não reexecuta sorteios. Para a
mesma semente e a mesma sequência de políticas, o resultado é idêntico. Isso é
coberto pelos testes.

## Testes executados

```bash
python -m pytest
```

Resultado efetivo: **85 testes passaram** neste ambiente (Python 3.14.4,
pygame 2.6.1, pytest 9.2.0). `ruff check` também passou sem apontamentos.

| Arquivo | Cobertura |
|---|---|
| `tests/test_dataset.py` | 26 letras, 10 por letra, 260 entradas, unicidade, normalização, K/W/Y. |
| `tests/test_rules.py` | Somas, zero, ciclos, configuração dos dois modos, vitória única, empate, derrota, todos em zero, tabela de estados. |
| `tests/test_engine.py` | Latências, máximo de 5 palavras, sem repetição, descarte, prioridade de STOP, callers simultâneos, limite, pontos 1/0/−1, vencedor único. |
| `tests/test_qlearning.py` | Atualização terminal positiva e negativa, última transição WAIT, desconto, exploração, desempate aleatório/WAIT, save/load. |
| `tests/test_reproducibility.py` | Partidas e treino reprodutíveis, avaliação reprodutível, velocidade da UI sem efeito, alternância de política. |
| `tests/test_training.py` | Artefatos completos, metadados de scoring, treino sem importar Pygame. |
| `tests/test_evaluation.py` | Métricas exclusivas, soma V+E+D=100%, relação de pontos, relatórios. |
| `tests/test_experiment.py` | Treino das duas variantes, avaliação cruzada, relatórios JSON/Markdown. |
| `tests/test_website_data.py` | Agregação STOP/ESPERAR, distribuição exata das letras, hipergeométrica de palavras e estatísticas de sementes. |
| `tests/test_ui.py` | Desenho headless com SDL dummy, botões e teclas. |

O teste de treino sem Pygame roda um subprocesso que importa
`stop_sim.training` e verifica que `pygame` não está em `sys.modules`.

## Decisões e suposições

1. **Vitória única:** a maior pontuação de palavras só vence se for estrita. Com
   empate no topo, `leaders` contém todos os empatados, `winner` é `None` e
   todos os líderes recebem 0.
2. **Derrota em `win_loss`:** quem não está entre os líderes recebe −1,
   inclusive se estiver empatado abaixo do topo. No empate geral em zero, todos
   são líderes e todos recebem 0.
3. **Partida:** o total de pontos é somado; o maior total vence se for único.
   Empate no topo é registrado como empate, sem vencedor único.
4. **Primeira decisão de A:** em `0,1 s`; não há decisão em `T_max`.
5. **Ordem de eventos:** limite → STOPs agendados → decisão de A → conclusões
   de palavras. Uma palavra que termine no instante do STOP não conta.
6. **Estado no tick:** conta palavras concluídas antes do instante da decisão.
7. **Linha de base:** A aleatório usa agendamento exato
   `U(t_base, T_max)`, como B–E. A política aprendida decide nos ticks.
8. **Desempate de Q:** treino com WAIT; avaliação com escolha aleatória entre
   as melhores ações. Nenhum dos dois favorece STOP.
9. **Configuração:** `scoring_mode` é `win_only` ou `win_loss`; `T_max` continua
   `5 × 1,5 × t_base`; máximo de palavras padrão é 5.
10. **K/W/Y:** empréstimos e nomes próprios documentados.
11. **Dependências:** sem `numpy`; stdlib para a lógica e Pygame só na UI.

## Limitações

* A política `win_loss` aprendida é conservadora e não vence nenhuma rodada na
  avaliação. Ela encontrou um ótimo local de risco zero (empate em zero), não
  uma política comprovadamente ótima. O estado não inclui identidade das
  palavras nem a pontuação corrente, e há apenas uma semente de treino.
* A política `win_only` tem 51,07% de derrotas; isso é aceitável sob 1/0/0, mas
  seria punido sob 1/0/−1. A avaliação cruzada quantifica exatamente essa
  diferença.
* O aprendizado é tabular e discreto; estados não visitados usam zero. Uma
  representação mais rica, mais episódios ou exploração diferente pode mudar os
  resultados.
* As métricas são observadas, não garantias. As taxas V/E/D somam 100% por
  rodada, mas as taxas de vitória de partida não têm essa propriedade.
* A interface foi validada com SDL `dummy` e screenshots; não havia display
  físico nesta sessão. O desenho e os controles são testados headless.
* O treino é determinístico para a mesma semente/configuração, exceto tempos de
  parede e timestamps nos metadados.

## Reprodutibilidade

* Sementes de rodada: SHA-256 de `seed | "round" | índice`.
* Política Q: RNG separado para exploração/desempate.
* Treino e avaliação usam sementes diferentes; as duas variantes usam as mesmas
  sementes entre si para uma comparação justa.
* O resultado da rodada é calculado antes da animação; velocidade não interfere.
* Reiniciar com a mesma semente e a mesma sequência de políticas reproduz a
  partida.
* A tabela Q registra `scoring_mode`; a compatibilidade de discretização é
  validada no carregamento.

Para reproduzir os números:

```bash
python -m stop_sim compare
```

`elapsed_seconds` varia com a máquina; as tabelas Q, as métricas e as sementes
não.

## Artefatos entregues

| Arquivo | Descrição |
|---|---|
| [data/words.json](data/words.json) | Dataset UTF-8 validado, 260 palavras. |
| [config/default.json](config/default.json) | Configuração padrão `win_only`. |
| [config/win_loss.json](config/win_loss.json) | Variante `win_loss`. |
| [artifacts/win_only/q_table.json](artifacts/win_only/q_table.json) | Q table 1/0/0. |
| [artifacts/win_loss/q_table.json](artifacts/win_loss/q_table.json) | Q table 1/0/−1. |
| [artifacts/win_only/training_history.csv](artifacts/win_only/training_history.csv) | Histórico 1/0/0. |
| [artifacts/win_loss/training_history.csv](artifacts/win_loss/training_history.csv) | Histórico 1/0/−1. |
| [artifacts/win_only/evaluation.md](artifacts/win_only/evaluation.md) | Avaliação 1/0/0. |
| [artifacts/win_loss/evaluation.md](artifacts/win_loss/evaluation.md) | Avaliação 1/0/−1. |
| [artifacts/comparison.md](artifacts/comparison.md) | Comparação completa e cruzada. |
| [artifacts/comparison.json](artifacts/comparison.json) | Dados da comparação. |
| [artifacts/ui_preview_win_only.png](artifacts/ui_preview_win_only.png) | UI com vitória única. |
| [artifacts/ui_preview_win_loss.png](artifacts/ui_preview_win_loss.png) | UI com empate conservador. |
| [website/index.html](website/index.html) | Relatório interativo com gráficos STOP × ESPERAR, treino e resultados. |
| [website/data.json](website/data.json) | Dados agregados usados pelo website. |
| [website/preview-top.png](website/preview-top.png) | Prévia visual do website. |
| [website/preview-math.png](website/preview-math.png) | Prévia da distribuição exata das letras. |
| [website/preview-seeds.png](website/preview-seeds.png) | Prévia do estudo de robustez entre 10 sementes. |
| `tests/` | 85 testes automatizados. |
| `requirements.txt` | Dependências mínimas. |

## Comandos executados nesta entrega

```bash
python -m pytest
.venv/bin/ruff check stop_sim tests
python -m stop_sim validate-dataset
python -m stop_sim compare --output-root artifacts
python -m stop_sim build-site
```

O site foi validado em Chromium headless (Playwright) em desktop e mobile, sem
erros de console ou requisições quebradas.

O `compare` treinou as duas variantes (1200 episódios cada), avaliou 300
partidas por avaliação (própria e cruzada) e gerou os relatórios.
Tempo aproximado do experimento completo nesta execução: 21 s. As prévias da
interface foram geradas com SDL `dummy`. Nenhum resultado foi inventado.
