(function () {
  "use strict";

  const DATA = window.STOP_DATA;
  if (!DATA || !DATA.modes) {
    const warning = document.createElement("div");
    warning.className = "noscript";
    warning.textContent =
      "Não foi possível carregar data.js. Gere os dados com `python -m stop_sim build-site`.";
    document.body.prepend(warning);
    return;
  }

  const SVG_NS = "http://www.w3.org/2000/svg";
  const COLORS = {
    wait: "#e7e3da",
    stop: "#6b675e",
    ended: "#d8d5cd",
    winOnly: "#1a1a18",
    winLoss: "#8b8477",
    win: "#1a1a18",
    tie: "#8b8477",
    loss: "#e8e4db",
    grid: "#d8d5cd",
    axis: "#a09a8d",
    text: "#6b675e",
    white: "#fafaf7",
    ink: "#1a1a18",
    line: "#d8d5cd",
  };

  const modeNames = {
    win_only: "1/0/0",
    win_loss: "1/0/−1",
  };
  const modeColors = {
    win_only: COLORS.winOnly,
    win_loss: COLORS.winLoss,
  };

  const fmtInt = (value) => new Intl.NumberFormat("pt-BR").format(value);
  const fmtPct = (value, digits = 2) =>
    `${(100 * value).toLocaleString("pt-BR", {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    })}%`;
  const fmtPct100 = (value, digits = 2) =>
    `${value.toLocaleString("pt-BR", {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    })}%`;
  const fmtSigned = (value, digits = 3) =>
    `${value >= 0 ? "+" : "−"}${Math.abs(value).toLocaleString("pt-BR", {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    })}`;
  const fmtDec = (value, digits = 2) =>
    value.toLocaleString("pt-BR", {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    });
  const fmtTime = (value) => `${fmtDec(value, 1)} s`;
  const fmtEpisode = (value) => fmtInt(value);

  function svgElement(name, attrs = {}) {
    const node = document.createElementNS(SVG_NS, name);
    Object.entries(attrs).forEach(([key, value]) => {
      if (value !== undefined && value !== null) node.setAttribute(key, String(value));
    });
    return node;
  }

  function appendSvg(parent, name, attrs = {}) {
    const node = svgElement(name, attrs);
    parent.appendChild(node);
    return node;
  }

  function textSvg(parent, text, attrs = {}) {
    const node = appendSvg(parent, "text", attrs);
    node.textContent = text;
    return node;
  }

  function createSvg(container, width, height) {
    container.innerHTML = "";
    container.style.position = "relative";
    const svg = appendSvg(container, "svg", {
      viewBox: `0 0 ${width} ${height}`,
      preserveAspectRatio: "xMidYMid meet",
      "aria-hidden": "true",
      focusable: "false",
    });
    const tooltip = document.createElement("div");
    tooltip.className = "chart-tooltip";
    container.appendChild(tooltip);
    return { svg, tooltip };
  }

  function showTooltip(container, tooltip, event, html) {
    tooltip.innerHTML = html;
    tooltip.classList.add("is-visible");
    const rect = container.getBoundingClientRect();
    let left = event.clientX - rect.left + 14;
    let top = event.clientY - rect.top + 14;
    tooltip.style.left = "0px";
    tooltip.style.top = "0px";
    const tooltipWidth = tooltip.offsetWidth;
    const tooltipHeight = tooltip.offsetHeight;
    if (left + tooltipWidth > rect.width - 4) {
      left = event.clientX - rect.left - tooltipWidth - 14;
    }
    if (top + tooltipHeight > rect.height - 4) {
      top = event.clientY - rect.top - tooltipHeight - 14;
    }
    tooltip.style.left = `${Math.max(4, left)}px`;
    tooltip.style.top = `${Math.max(4, top)}px`;
  }

  function hideTooltip(tooltip) {
    tooltip.classList.remove("is-visible");
  }

  function dotHTML(color) {
    return `<span class="tt-dot" style="background:${color}"></span>`;
  }

  function roundedPath(points) {
    if (!points.length) return "";
    return points
      .map((point, index) => `${index === 0 ? "M" : "L"} ${point.x.toFixed(2)} ${point.y.toFixed(2)}`)
      .join(" ");
  }

  function areaPath(times, lower, upper, xScale, yScale) {
    const top = times.map((time, index) => ({
      x: xScale(time),
      y: yScale(upper[index]),
    }));
    const bottom = times
      .map((time, index) => ({ x: xScale(time), y: yScale(lower[index]) }))
      .reverse();
    return `${roundedPath(top)} L ${bottom[0].x.toFixed(2)} ${bottom[0].y.toFixed(2)} ${bottom
      .slice(1)
      .map((point) => `L ${point.x.toFixed(2)} ${point.y.toFixed(2)}`)
      .join(" ")} Z`;
  }

  function addYGrid(svg, plot, yScale, ticks, labels, width) {
    ticks.forEach((value) => {
      const y = yScale(value);
      appendSvg(svg, "line", {
        class: "grid-line",
        x1: plot.left,
        x2: width - plot.right,
        y1: y,
        y2: y,
      });
      textSvg(svg, labels(value), {
        class: "axis-label",
        x: plot.left - 9,
        y: y + 3,
        "text-anchor": "end",
      });
    });
  }

  function addXAxis(svg, plot, xScale, ticks, labels, height) {
    ticks.forEach((value) => {
      const x = xScale(value);
      appendSvg(svg, "line", {
        class: "grid-line",
        x1: x,
        x2: x,
        y1: plot.top,
        y2: height - plot.bottom,
      });
      textSvg(svg, labels(value), {
        class: "axis-label",
        x,
        y: height - plot.bottom + 19,
        "text-anchor": "middle",
      });
    });
  }

  function addAxisTitle(svg, text, x, y, anchor = "middle") {
    textSvg(svg, text, {
      class: "axis-title",
      x,
      y,
      "text-anchor": anchor,
    });
  }

  function renderBehaviorChart(containerId, modeId) {
    const container = document.getElementById(containerId);
    if (!container) return;
    const behavior = DATA.modes[modeId].behavior;
    const times = behavior.times;
    const width = 660;
    const height = 338;
    const plot = { left: 44, right: 18, top: 24, bottom: 38 };
    const xMax = Math.max(1, times[times.length - 1]);
    const innerWidth = width - plot.left - plot.right;
    const innerHeight = height - plot.top - plot.bottom;
    const xScale = (value) => plot.left + (value / xMax) * innerWidth;
    const yScale = (value) => plot.top + (1 - value / 100) * innerHeight;

    const { svg, tooltip } = createSvg(container, width, height);
    const defs = appendSvg(svg, "defs");
    const patternId = `hatch-${modeId}`;
    const pattern = appendSvg(defs, "pattern", {
      id: patternId,
      width: 7,
      height: 7,
      patternUnits: "userSpaceOnUse",
      patternTransform: "rotate(45)",
    });
    appendSvg(pattern, "rect", {
      width: 7,
      height: 7,
      fill: COLORS.ended,
      opacity: 0.48,
    });
    appendSvg(pattern, "line", {
      x1: 0,
      y1: 0,
      x2: 0,
      y2: 7,
      stroke: "#b8b1a4",
      "stroke-width": 1,
    });

    addYGrid(
      svg,
      plot,
      yScale,
      [0, 25, 50, 75, 100],
      (value) => `${value}%`,
      width
    );
    addXAxis(svg, plot, xScale, [0, 1, 2, 3, 4, 5, 6, 7, 8].filter((tick) => tick <= xMax), (value) => `${value} s`, height);
    addAxisTitle(svg, "tempo simulado na rodada", plot.left + innerWidth / 2, height - 7);

    const waitUpper = behavior.waiting_pct;
    const stopUpper = behavior.waiting_pct.map(
      (value, index) => value + behavior.stopped_pct[index]
    );
    const zero = behavior.waiting_pct.map(() => 0);
    const areas = [
      {
        lower: zero,
        upper: waitUpper,
        fill: COLORS.wait,
        opacity: 1,
      },
      {
        lower: waitUpper,
        upper: stopUpper,
        fill: COLORS.stop,
        opacity: 1,
      },
      {
        lower: stopUpper,
        upper: behavior.waiting_pct.map(() => 100),
        fill: `url(#${patternId})`,
        opacity: 1,
      },
    ];
    areas.forEach((area) => {
      appendSvg(svg, "path", {
        d: areaPath(times, area.lower, area.upper, xScale, yScale),
        fill: area.fill,
        opacity: area.opacity,
      });
    });

    // Delimita a faixa dourada de STOP para dar leitura mesmo em telas pequenas.
    appendSvg(svg, "path", {
      d: roundedPath(
        times.map((time, index) => ({
          x: xScale(time),
          y: yScale(waitUpper[index]),
        }))
      ),
      fill: "none",
      stroke: "rgba(250, 250, 247, 0.55)",
      "stroke-width": 1,
    });

    if (xMax >= 1) {
      const markerX = xScale(1);
      appendSvg(svg, "line", {
        class: "marker-line",
        x1: markerX,
        x2: markerX,
        y1: plot.top,
        y2: height - plot.bottom,
      });
      const pillWidth = 36;
      const pillX = Math.min(markerX + 4, width - plot.right - pillWidth);
      appendSvg(svg, "rect", {
        x: pillX,
        y: plot.top + 2,
        width: pillWidth,
        height: 15,
        rx: 4,
        fill: "rgba(250, 250, 247, 0.92)",
        stroke: "#d8d5cd",
      });
      textSvg(svg, "1,0 s", {
        class: "marker-label",
        x: pillX + 6,
        y: plot.top + 12.5,
      });
    }

    const hoverLine = appendSvg(svg, "line", {
      class: "hover-line",
      x1: plot.left,
      x2: plot.left,
      y1: plot.top,
      y2: height - plot.bottom,
      opacity: 0,
    });
    const overlay = appendSvg(svg, "rect", {
      x: plot.left,
      y: plot.top,
      width: innerWidth,
      height: innerHeight,
      fill: "transparent",
      cursor: "crosshair",
    });

    overlay.addEventListener("pointermove", (event) => {
      const rect = svg.getBoundingClientRect();
      const svgX = ((event.clientX - rect.left) / rect.width) * width;
      if (svgX < plot.left || svgX > width - plot.right) {
        hoverLine.setAttribute("opacity", "0");
        hideTooltip(tooltip);
        return;
      }
      const fraction = (svgX - plot.left) / innerWidth;
      const time = fraction * xMax;
      let index = Math.round(time / 0.1);
      index = Math.max(0, Math.min(times.length - 1, index));
      const active = times[index];
      const x = xScale(active);
      hoverLine.setAttribute("x1", x);
      hoverLine.setAttribute("x2", x);
      hoverLine.setAttribute("opacity", "1");
      const rows = [
        ["wait", "Ainda em ESPERAR", behavior.waiting_pct[index], behavior.waiting_counts[index]],
        ["stop", "STOP de A", behavior.stopped_pct[index], behavior.stopped_counts[index]],
        [
          "ended",
          "Encerrada sem STOP de A",
          behavior.ended_without_a_stop_pct[index],
          behavior.ended_without_a_stop_counts[index],
        ],
      ];
      const html = [
        `<div class="tt-title">t = ${fmtDec(active, 1)} s</div>`,
        ...rows.map(
          ([kind, label, value, count]) =>
            `<div class="tt-row">${dotHTML(COLORS[kind])}<span>${label}</span><b>${fmtPct100(
              value
            )} · ${fmtInt(count)}</b></div>`
        ),
      ].join("");
      showTooltip(container, tooltip, event, html);
    });
    overlay.addEventListener("pointerleave", () => {
      hoverLine.setAttribute("opacity", "0");
      hideTooltip(tooltip);
    });

    const summary = document.createElement("p");
    summary.className = "sr-only";
    summary.textContent = `No tempo final de ${fmtDec(xMax, 1)} segundos, ${fmtPct100(
      behavior.stopped_pct[behavior.stopped_pct.length - 1]
    )} das rodadas já tiveram STOP de A.`;
    container.appendChild(summary);
  }

  function movingAverage(points, windowSize) {
    if (!points.length) return [];
    const radius = Math.floor(windowSize / 2);
    return points.map((point, index) => {
      const start = Math.max(0, index - radius);
      const end = Math.min(points.length, index + radius + 1);
      const values = points.slice(start, end).map((item) => item.value);
      return {
        episode: point.episode,
        value: values.reduce((sum, value) => sum + value, 0) / values.length,
      };
    });
  }

  function renderTrainingChart(containerId, metric, options) {
    const container = document.getElementById(containerId);
    if (!container) return;
    const modes = DATA.meta.scoring_modes;
    const series = modes.map((mode) => {
      const points = DATA.modes[mode].training.series.map((row) => ({
        episode: row.episode,
        value: row[metric] * options.scale,
        epsilon: row.epsilon,
      }));
      return {
        mode,
        points,
        smooth: movingAverage(points, 9),
        color: modeColors[mode],
      };
    });

    const width = 660;
    const height = 338;
    const plot = { left: 48, right: 58, top: 26, bottom: 38 };
    const innerWidth = width - plot.left - plot.right;
    const innerHeight = height - plot.top - plot.bottom;
    const episodeMax = Math.max(
      ...series.map((item) => item.points[item.points.length - 1].episode)
    );
    const xScale = (value) => plot.left + (value / episodeMax) * innerWidth;
    const yScale = (value) => plot.top + (1 - value / options.yMax) * innerHeight;

    const { svg, tooltip } = createSvg(container, width, height);
    const yTicks = options.yTicks;
    addYGrid(svg, plot, yScale, yTicks, options.yFormat, width);
    const xTicks = [1, 300, 600, 900, 1200].filter((tick) => tick <= episodeMax);
    addXAxis(svg, plot, xScale, xTicks, (value) => fmtEpisode(value), height);
    addAxisTitle(svg, options.xLabel, plot.left + innerWidth / 2, height - 7);
    addAxisTitle(svg, options.yLabel, plot.left, plot.top - 9, "start");

    const firstEpsilonLow = series
      .flatMap((item) => item.points)
      .filter((point) => point.epsilon <= 0.0505)
      .sort((a, b) => a.episode - b.episode)[0];
    if (firstEpsilonLow) {
      const markerX = xScale(firstEpsilonLow.episode);
      appendSvg(svg, "line", {
        class: "marker-line",
        x1: markerX,
        x2: markerX,
        y1: plot.top,
        y2: height - plot.bottom,
      });
      textSvg(svg, `ε = 0,05`, {
        class: "marker-label",
        x: markerX - 4,
        y: plot.top + 10,
        "text-anchor": "end",
      });
    }

    series.forEach((item) => {
      appendSvg(svg, "path", {
        d: roundedPath(
          item.points.map((point) => ({
            x: xScale(point.episode),
            y: yScale(point.value),
          }))
        ),
        fill: "none",
        stroke: item.color,
        "stroke-width": 1,
        opacity: 0.2,
        "stroke-dasharray": item.mode === "win_loss" ? "4 4" : undefined,
      });
      appendSvg(svg, "path", {
        d: roundedPath(
          item.smooth.map((point) => ({
            x: xScale(point.episode),
            y: yScale(point.value),
          }))
        ),
        fill: "none",
        stroke: item.color,
        "stroke-width": 1.5,
        "stroke-linejoin": "round",
        "stroke-linecap": "round",
        "stroke-dasharray": item.mode === "win_loss" ? "5 4" : undefined,
      });
    });

    const hoverLine = appendSvg(svg, "line", {
      class: "hover-line",
      x1: plot.left,
      x2: plot.left,
      y1: plot.top,
      y2: height - plot.bottom,
      opacity: 0,
    });
    const overlay = appendSvg(svg, "rect", {
      x: plot.left,
      y: plot.top,
      width: innerWidth,
      height: innerHeight,
      fill: "transparent",
      cursor: "crosshair",
    });
    overlay.addEventListener("pointermove", (event) => {
      const rect = svg.getBoundingClientRect();
      const svgX = ((event.clientX - rect.left) / rect.width) * width;
      if (svgX < plot.left || svgX > width - plot.right) {
        hoverLine.setAttribute("opacity", "0");
        hideTooltip(tooltip);
        return;
      }
      const episode = Math.round(((svgX - plot.left) / innerWidth) * episodeMax);
      const x = xScale(episode);
      hoverLine.setAttribute("x1", x);
      hoverLine.setAttribute("x2", x);
      hoverLine.setAttribute("opacity", "1");
      const rows = series.map((item) => {
        const nearest = item.smooth.reduce((best, point) =>
          Math.abs(point.episode - episode) < Math.abs(best.episode - episode)
            ? point
            : best
        );
        return `<div class="tt-row">${dotHTML(item.color)}<span>${modeNames[item.mode]}</span><b>${options.valueFormat(
          nearest.value
        )}</b></div>`;
      });
      showTooltip(
        container,
        tooltip,
        event,
        `<div class="tt-title">episódio ${fmtEpisode(episode)}</div>${rows.join("")}`
      );
    });
    overlay.addEventListener("pointerleave", () => {
      hoverLine.setAttribute("opacity", "0");
      hideTooltip(tooltip);
    });
  }

  function renderOutcomeBars() {
    const root = document.getElementById("outcome-bars");
    if (!root) return;
    const rows = [];
    DATA.meta.scoring_modes.forEach((mode) => {
      ["random", "learned"].forEach((policy) => {
        rows.push({
          mode,
          policy,
          metrics: DATA.modes[mode].evaluation[policy],
        });
      });
    });
    root.innerHTML = "";
    rows.forEach(({ mode, policy, metrics }) => {
      const row = document.createElement("div");
      row.className = "outcome-row";
      const head = document.createElement("div");
      head.className = "outcome-row-head";
      head.innerHTML = `
        <span class="tag ${mode === "win_only" ? "tag-cyan" : "tag-gold"}">${modeNames[mode]}</span>
        <span>${policy === "random" ? "aleatório" : "aprendido"}</span>
        <span class="outcome-points">${fmtSigned(metrics.a_mean_round_points)} pts/rodada</span>
      `;
      const track = document.createElement("div");
      track.className = "outcome-track";
      const segments = [
        ["win", metrics.a_unique_win_rate],
        ["tie", metrics.a_tie_rate],
        ["loss", metrics.a_loss_rate],
      ];
      segments.forEach(([kind, value]) => {
        if (value <= 0.0001) return;
        const segment = document.createElement("div");
        segment.className = `outcome-seg ${kind}`;
        segment.style.width = `${(value * 100).toFixed(4)}%`;
        if (value >= 0.075) segment.textContent = fmtPct(value);
        segment.title = `${kind === "win" ? "Vitória única" : kind === "tie" ? "Empate" : "Derrota"}: ${fmtPct(value)}`;
        track.appendChild(segment);
      });
      const labels = document.createElement("div");
      labels.className = "outcome-labels";
      labels.innerHTML = `
        <span>V ${fmtPct(metrics.a_unique_win_rate)}</span>
        <span>E ${fmtPct(metrics.a_tie_rate)}</span>
        <span>D ${fmtPct(metrics.a_loss_rate)}</span>
        <span>${fmtPct(metrics.a_stop_frequency)} STOP de A</span>
      `;
      row.append(head, track, labels);
      root.appendChild(row);
    });
  }

  function renderCrossPoints() {
    const root = document.getElementById("cross-points");
    if (!root) return;
    const cross = DATA.cross_evaluation;
    const policies = ["win_only", "win_loss"];
    const targets = ["win_only", "win_loss"];
    const values = [];
    policies.forEach((policy) => {
      targets.forEach((target) => {
        const metrics = cross[`${policy}__${target}`];
        if (metrics) values.push(metrics.a_mean_round_points);
      });
    });
    const maxAbs = Math.max(0.3, ...values.map((value) => Math.abs(value))) * 1.1;
    root.innerHTML = "";
    policies.forEach((policy) => {
      const policyBlock = document.createElement("div");
      policyBlock.className = "cross-policy";
      const title = document.createElement("div");
      title.className = "cross-policy-title";
      title.innerHTML = `<span class="tag ${policy === "win_only" ? "tag-cyan" : "tag-gold"}">${modeNames[policy]}</span><span>política treinada nessa regra</span>`;
      policyBlock.appendChild(title);
      targets.forEach((target) => {
        const metrics = cross[`${policy}__${target}`];
        if (!metrics) return;
        const value = metrics.a_mean_round_points;
        const row = document.createElement("div");
        row.className = "cross-row";
        const label = document.createElement("span");
        label.innerHTML = `<span class="tag ${target === "win_only" ? "tag-cyan" : "tag-gold"}">${modeNames[target]}</span>`;
        const track = document.createElement("div");
        track.className = "cross-track";
        const fill = document.createElement("div");
        fill.className = `cross-fill ${value >= 0 ? "positive" : "negative"}`;
        fill.style.width = `${(Math.abs(value) / maxAbs) * 50}%`;
        fill.title = `V ${fmtPct(metrics.a_unique_win_rate)} · E ${fmtPct(metrics.a_tie_rate)} · D ${fmtPct(metrics.a_loss_rate)}`;
        track.appendChild(fill);
        const valueNode = document.createElement("span");
        valueNode.className = "cross-value";
        valueNode.textContent = fmtSigned(value);
        row.append(label, track, valueNode);
        policyBlock.appendChild(row);
      });
      root.appendChild(policyBlock);
    });
  }


  function renderWordExample() {
    const root = document.getElementById("word-example");
    const example = DATA.math && DATA.math.word_example;
    if (!root || !example) return;
    const meta = document.getElementById("word-example-meta");
    if (meta) {
      meta.textContent = `letra ${example.letter} · ${fmtTime(example.duration)} · semente ${example.seed}`;
    }
    const rows = example.words
      .map(
        (entry) => `
          <tr>
            <td>${entry.word}</td>
            <td>${entry.agents.join(", ")}</td>
            <td class="num">${entry.frequency}</td>
            <td class="num">${entry.points_each}</td>
            <td class="num">${entry.total_awarded}</td>
          </tr>`
      )
      .join("");
    const agents = Object.keys(example.agent_scores)
      .sort()
      .map((agent) => {
        const winner = example.winner === agent ? '<span class="winner-mark">venceu</span>' : "";
        return `<span class="agent-score"><span>${agent}</span><strong>${example.agent_scores[agent]}</strong>${winner}</span>`;
      })
      .join("");
    root.innerHTML = `
      <div class="table-scroll">
        <table class="word-table">
          <thead>
            <tr><th>palavra</th><th>agentes</th><th class="num">freq.</th><th class="num">pts/agente</th><th class="num">total</th></tr>
          </thead>
          <tbody>${rows}</tbody>
        </table>
      </div>
      <div class="agent-scores">${agents}</div>
    `;
  }

  function renderLetterDistribution() {
    const container = document.getElementById("letter-distribution");
    const math = DATA.math && DATA.math.letter_distribution;
    if (!container || !math) return;
    const width = 720;
    const height = 310;
    const plot = { left: 55, right: 24, top: 26, bottom: 40 };
    const innerWidth = width - plot.left - plot.right;
    const innerHeight = height - plot.top - plot.bottom;
    const yMax = 12;
    const letters = math.letters;
    const xScale = (index) => plot.left + ((index + 0.5) / letters.length) * innerWidth;
    const yScale = (value) => plot.top + (1 - value / yMax) * innerHeight;
    const { svg, tooltip } = createSvg(container, width, height);
    const yTicks = [0, 3, 6, 9, 12];
    addYGrid(svg, plot, yScale, yTicks, (value) => `${value}%`, width);
    addXAxis(svg, plot, xScale, [], () => "", height);
    addAxisTitle(svg, "probabilidade (%)", plot.left, plot.top - 9, "start");
    addAxisTitle(svg, "letra sorteada", plot.left + innerWidth / 2, height - 7);

    letters.forEach((entry, index) => {
      const x = xScale(index);
      const probability = entry.probability * 100;
      const y = yScale(probability);
      appendSvg(svg, "line", {
        x1: x,
        x2: x,
        y1: yScale(0),
        y2: y,
        stroke: COLORS.line,
        "stroke-width": 1,
      });
      const dot = appendSvg(svg, "circle", {
        cx: x,
        cy: y,
        r: probability > 0 ? 3.2 : 2.2,
        fill: probability > 0 ? COLORS.ink : COLORS.paper,
        stroke: COLORS.muted || COLORS.text,
        "stroke-width": 1,
      });
      textSvg(svg, entry.letter, {
        class: "axis-label",
        x,
        y: height - plot.bottom + 20,
        "text-anchor": "middle",
      });
      const hit = appendSvg(svg, "circle", {
        cx: x,
        cy: y,
        r: 11,
        fill: "transparent",
        cursor: "crosshair",
      });
      const show = (event) => {
        dot.setAttribute("r", "5");
        showTooltip(
          container,
          tooltip,
          event,
          `<div class="tt-title">${entry.letter} · soma ${entry.sum}</div>
           <div class="tt-row">${dotHTML(COLORS.ink)}<span>P(letra)</span><b>${fmtPct(entry.probability, 3)}</b></div>
           <div class="tt-row">${dotHTML(COLORS.line)}<span>redraw</span><b>${fmtPct(math.redraw_probability, 4)}</b></div>`
        );
      };
      hit.addEventListener("pointermove", show);
      hit.addEventListener("pointerleave", () => {
        dot.setAttribute("r", probability > 0 ? "3.2" : "2.2");
        hideTooltip(tooltip);
      });
    });
    // A letra Z não é alcançável; a marca fica no eixo, com uma anotação discreta.
    const zX = xScale(letters.length - 1);
    textSvg(svg, "Z · 0", {
      class: "marker-label",
      x: zX,
      y: yScale(0) - 8,
      "text-anchor": "middle",
    });
  }

  function renderSeedStudy() {
    const container = document.getElementById("seed-study");
    const study = DATA.seed_study;
    if (!container || !study) return;
    const meta = document.getElementById("seed-study-meta");
    if (meta) {
      meta.textContent = `${study.seeds.length} sementes × ${study.matches_per_seed} partidas · IC95%`;
    }
    const width = 720;
    const height = 330;
    const plot = { left: 190, right: 28, top: 28, bottom: 47 };
    const innerWidth = width - plot.left - plot.right;
    const innerHeight = height - plot.top - plot.bottom;
    const policies = study.policies;
    const allRates = policies.flatMap((policy) =>
      policy.per_seed.map((row) => row.unique_win_rate)
    );
    const xMax = Math.max(0.35, Math.ceil((Math.max(...allRates) * 1.2) / 0.05) * 0.05);
    const xScale = (value) => plot.left + (value / xMax) * innerWidth;
    const rowHeight = innerHeight / policies.length;
    const rowY = (index) => plot.top + rowHeight * (index + 0.5);
    const { svg, tooltip } = createSvg(container, width, height);
    const xTicks = [0, 0.1, 0.2, 0.3, 0.4].filter((tick) => tick <= xMax);
    xTicks.forEach((tick) => {
      const x = xScale(tick);
      appendSvg(svg, "line", {
        class: "grid-line",
        x1: x,
        x2: x,
        y1: plot.top,
        y2: height - plot.bottom,
      });
      textSvg(svg, fmtPct(tick), {
        class: "axis-label",
        x,
        y: height - plot.bottom + 20,
        "text-anchor": "middle",
      });
    });
    addAxisTitle(svg, "vitória única por rodada", plot.left + innerWidth / 2, height - 7);
    policies.forEach((policy, policyIndex) => {
      const y = rowY(policyIndex);
      appendSvg(svg, "line", {
        x1: plot.left,
        x2: width - plot.right,
        y1: y,
        y2: y,
        stroke: COLORS.line,
        "stroke-width": 1,
      });
      textSvg(svg, policy.label, {
        x: plot.left - 14,
        y: y + 4,
        "text-anchor": "end",
        fill: COLORS.ink,
        "font-size": 11,
        "font-family": "var(--font-sans)",
      });
      policy.per_seed.forEach((row, seedIndex) => {
        const jitter = ((seedIndex % 3) - 1) * 4.2;
        const cx = xScale(row.unique_win_rate);
        const cy = y + jitter;
        appendSvg(svg, "circle", {
          cx,
          cy,
          r: 3.3,
          fill: COLORS.ink,
          opacity: 0.78,
        });
        const hit = appendSvg(svg, "circle", {
          cx,
          cy,
          r: 9,
          fill: "transparent",
          cursor: "crosshair",
        });
        const show = (event) =>
          showTooltip(
            container,
            tooltip,
            event,
            `<div class="tt-title">${policy.label}</div>
             <div class="tt-row"><span>semente</span><b>${row.seed}</b></div>
             <div class="tt-row"><span>vitória</span><b>${fmtPct(row.unique_win_rate)}</b></div>
             <div class="tt-row"><span>pts/rodada</span><b>${fmtSigned(row.mean_round_points)}</b></div>
             <div class="tt-row"><span>palavras</span><b>${fmtDec(row.mean_word_score, 2)}</b></div>`
          );
        hit.addEventListener("pointermove", show);
        hit.addEventListener("pointerleave", () => hideTooltip(tooltip));
      });
      const mean = policy.summary.unique_win_rate.mean;
      const meanX = xScale(mean);
      appendSvg(svg, "line", {
        x1: meanX,
        x2: meanX,
        y1: y - 11,
        y2: y + 11,
        stroke: COLORS.ink,
        "stroke-width": 2,
      });
    });
  }

  function renderSeedSummary() {
    const root = document.getElementById("seed-summary");
    const study = DATA.seed_study;
    if (!root || !study) return;
    const rows = study.policies
      .map((policy) => {
        const s = policy.summary;
        const pct = (metric) =>
          `${fmtPct(s[metric].mean)} <span class="seed-label">± ${fmtPct(
            s[metric].ci95
          )}</span>`;
        const signed = (metric) =>
          `${fmtSigned(s[metric].mean)} <span class="seed-label">± ${fmtSigned(
            s[metric].ci95
          )}</span>`;
        const dec = (metric) =>
          `${fmtDec(s[metric].mean, 2)} <span class="seed-label">± ${fmtDec(
            s[metric].ci95,
            2
          )}</span>`;
        return `<tr>
          <td>${policy.label}<span class="seed-label">${policy.scoring_mode === "win_only" ? "1/0/0" : "1/0/−1"}</span></td>
          <td>${pct("unique_win_rate")}</td>
          <td>${signed("mean_round_points")}</td>
          <td>${dec("mean_word_score")}</td>
          <td>${pct("stop_frequency")}</td>
          <td>${fmtDec(s.mean_duration.mean, 2)} s<span class="seed-label">± ${fmtDec(s.mean_duration.ci95, 2)}</span></td>
        </tr>`;
      })
      .join("");
    root.innerHTML = `
      <table class="seed-table">
        <thead><tr><th>política</th><th>vitória única</th><th>pts/rodada</th><th>palavras</th><th>STOP</th><th>duração</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>
    `;
  }

  function renderMeta() {
    const generated = new Date(DATA.generated_at);
    const generatedEl = document.getElementById("generated-at");
    if (generatedEl && !Number.isNaN(generated.getTime())) {
      generatedEl.textContent = `dados de ${generated.toLocaleDateString("pt-BR", {
        day: "2-digit",
        month: "short",
        year: "numeric",
      })} · ${generated.toLocaleTimeString("pt-BR", {
        hour: "2-digit",
        minute: "2-digit",
      })}`;
    }
  }

  renderBehaviorChart("behavior-win_only", "win_only");
  renderBehaviorChart("behavior-win_loss", "win_loss");
  renderTrainingChart("training-stop", "stop_frequency", {
    yMax: 100,
    yTicks: [0, 25, 50, 75, 100],
    yFormat: (value) => `${value}%`,
    valueFormat: (value) => fmtPct100(value, 1),
    scale: 100,
    xLabel: "episódio de treino",
    yLabel: "STOP de A",
  });
  renderTrainingChart("training-duration", "mean_duration", {
    yMax: 2.5,
    yTicks: [0, 0.5, 1, 1.5, 2, 2.5],
    yFormat: (value) => `${fmtDec(value, 1)} s`,
    valueFormat: (value) => `${fmtDec(value, 2)} s`,
    scale: 1,
    xLabel: "episódio de treino",
    yLabel: "duração média",
  });
  renderWordExample();
  renderLetterDistribution();
  renderSeedStudy();
  renderSeedSummary();
  renderOutcomeBars();
  renderCrossPoints();
  renderMeta();
})();
