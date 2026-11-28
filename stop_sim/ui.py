"""Interface Pygame.

Separação explícita de informação:

* o motor/política decide usando somente ``PublicState``;
* esta interface recebe o ``RoundResult`` completo, que inclui palavras
  descartadas, Q-values e o resultado final, e os usa apenas para visualização
  e análise (rótulos "UI" e "análise").
* a rodada é simulada antes da reprodução; mudar a velocidade ou pausar nunca
  altera sorteios nem resultados.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pygame

from .config import SimulationConfig, UIConfig
from .dataset import Dataset
from .engine import public_state
from .models import AGENT_IDS, Action, DecisionRecord, RoundResult
from .qlearning import QTable
from .session import MatchSession

CANVAS_W = 1280
CANVAS_H = 800
MARGIN = 24

COLOR_BG = (13, 17, 28)
COLOR_BG_GLOW = (22, 32, 55)
COLOR_PANEL = (23, 30, 47)
COLOR_PANEL_ALT = (29, 38, 59)
COLOR_ROW = (27, 35, 54)
COLOR_ROW_A = (30, 45, 68)
COLOR_BORDER = (52, 67, 96)
COLOR_TEXT = (232, 238, 249)
COLOR_MUTED = (145, 159, 188)
COLOR_ACCENT = (83, 194, 255)
COLOR_ACCENT_DARK = (32, 92, 130)
COLOR_GOLD = (255, 204, 92)
COLOR_GREEN = (103, 221, 146)
COLOR_RED = (255, 118, 118)
COLOR_PURPLE = (184, 155, 255)


def _font_path(bold: bool = False) -> str | None:
    name = "dejavusans"
    return pygame.font.match_font(name, bold=bold)


def load_font(size: int, bold: bool = False) -> pygame.font.Font:
    path = _font_path(bold)
    if path:
        return pygame.font.Font(path, size)
    return pygame.font.Font(None, size)


def fmt_number(value: float, decimals: int = 2) -> str:
    text = f"{value:.{decimals}f}"
    return text.replace(".", ",")


def fmt_points(points: int) -> str:
    return f"{points:+d}" if points else "0"


def draw_text(
    surface: pygame.Surface,
    font: pygame.font.Font,
    text: str,
    color: tuple[int, int, int],
    position: tuple[int, int],
    anchor: str = "topleft",
) -> pygame.Rect:
    rendered = font.render(text, True, color)
    rect = rendered.get_rect()
    setattr(rect, anchor, position)
    surface.blit(rendered, rect)
    return rect


def panel(
    surface: pygame.Surface,
    rect: pygame.Rect,
    fill: tuple[int, int, int] = COLOR_PANEL,
    border: tuple[int, int, int] = COLOR_BORDER,
    radius: int = 12,
) -> None:
    pygame.draw.rect(surface, fill, rect, border_radius=radius)
    pygame.draw.rect(surface, border, rect, width=1, border_radius=radius)


def wrap_text(
    font: pygame.font.Font,
    text: str,
    max_width: int,
    max_lines: int = 2,
) -> list[str]:
    if not text:
        return []
    words = text.split(" ")
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = word if not current else f"{current} {word}"
        if font.size(candidate)[0] <= max_width:
            current = candidate
            continue
        if current:
            lines.append(current)
            current = word
        else:
            # Palavra isolada maior que a coluna: corta com reticências.
            clipped = word
            while clipped and font.size(clipped + "…")[0] > max_width:
                clipped = clipped[:-1]
            lines.append(clipped + "…")
            current = ""
        if len(lines) >= max_lines:
            break
    if current and len(lines) < max_lines:
        lines.append(current)
    if len(lines) > max_lines:
        lines = lines[:max_lines]
    return lines


@dataclass
class Button:
    action: str
    rect: pygame.Rect
    label: str
    enabled: bool = True


class StopApp:
    """Aplicação Pygame. ``draw`` é separado do loop para testes headless."""

    def __init__(
        self,
        simulation: SimulationConfig,
        dataset: Dataset,
        ui_config: UIConfig,
        q_table: QTable | None = None,
        q_metadata: dict[str, Any] | None = None,
        seed: int | None = None,
        initial_mode: str = "learned",
        initial_speed: float | None = None,
    ) -> None:
        self.sim = simulation
        self.dataset = dataset
        self.q_table = q_table
        self.q_metadata = q_metadata or {}
        self.ui_config = ui_config
        self.seed = ui_config.seed if seed is None else int(seed)
        self.session = MatchSession(
            simulation=simulation,
            dataset=dataset,
            q_table=q_table,
            seed=self.seed,
            mode=initial_mode,
            speed=ui_config.playback_speed if initial_speed is None else initial_speed,
        )
        self.fonts = {
            "title": load_font(27, bold=True),
            "subtitle": load_font(14),
            "round": load_font(20, bold=True),
            "panel_title": load_font(16, bold=True),
            "body": load_font(16),
            "body_bold": load_font(16, bold=True),
            "small": load_font(13),
            "tiny": load_font(11),
            "agent": load_font(21, bold=True),
            "finger": load_font(25, bold=True),
            "letter": load_font(64, bold=True),
            "big": load_font(22, bold=True),
            "button": load_font(14, bold=True),
            "score": load_font(19, bold=True),
        }
        self.canvas = pygame.Surface((CANVAS_W, CANVAS_H))
        self.screen = pygame.display.set_mode((ui_config.width, ui_config.height))
        pygame.display.set_caption("STOP — 5 agentes • Q-learning")
        self.clock = pygame.time.Clock()
        self.running = True
        self.toast = ""
        self.toast_timer = 0.0
        self.buttons: list[Button] = []

    # ------------------------------------------------------------------ loop

    def run(self) -> int:
        while self.running:
            real_dt = min(self.clock.tick(self.ui_config.fps) / 1000.0, 0.25)
            self.handle_events()
            if not self.running:
                break
            self.session.update(real_dt)
            if self.toast_timer > 0:
                self.toast_timer = max(0.0, self.toast_timer - real_dt)
            self.draw()
            pygame.display.flip()
        pygame.quit()
        return 0

    def _set_toast(self, message: str, seconds: float = 2.5) -> None:
        self.toast = message
        self.toast_timer = seconds

    def handle_events(self) -> None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
                return
            if event.type == pygame.KEYDOWN:
                self._handle_key(event.key)
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                self._handle_click(event.pos)

    def _handle_key(self, key: int) -> None:
        if key == pygame.K_ESCAPE:
            self.running = False
        elif key == pygame.K_SPACE:
            self.session.toggle_pause()
        elif key == pygame.K_n:
            self.session.next_round()
        elif key == pygame.K_r:
            self.session.restart()
            self._set_toast("Partida reiniciada com a mesma semente.")
        elif key == pygame.K_p:
            self._toggle_policy()
        elif key in (pygame.K_PLUS, pygame.K_KP_PLUS, pygame.K_EQUALS):
            self._change_speed(1.5)
        elif key in (pygame.K_MINUS, pygame.K_KP_MINUS):
            self._change_speed(1 / 1.5)

    def _canvas_mouse(self, pos: tuple[int, int]) -> tuple[int, int]:
        width, height = self.ui_config.width, self.ui_config.height
        return (
            int(pos[0] * CANVAS_W / width),
            int(pos[1] * CANVAS_H / height),
        )

    def _handle_click(self, pos: tuple[int, int]) -> None:
        canvas_pos = self._canvas_mouse(pos)
        for button in self.buttons:
            if button.enabled and button.rect.collidepoint(canvas_pos):
                self._activate(button.action)
                return

    def _activate(self, action: str) -> None:
        if action == "quit":
            self.running = False
        elif action == "pause":
            self.session.toggle_pause()
        elif action == "next":
            self.session.next_round()
        elif action == "restart":
            self.session.restart()
            self._set_toast("Partida reiniciada com a mesma semente.")
        elif action == "policy":
            self._toggle_policy()
        elif action == "speed_down":
            self._change_speed(1 / 1.5)
        elif action == "speed_up":
            self._change_speed(1.5)

    def _toggle_policy(self) -> None:
        if self.session.toggle_mode():
            self._set_toast(f"Política da próxima rodada: {self.session.mode_label}")
        else:
            self._set_toast("Tabela Q indisponível: treine antes de usar A aprendido.")

    def _change_speed(self, factor: float) -> None:
        new_speed = max(0.25, min(32.0, self.session.speed * factor))
        self.session.set_speed(round(new_speed, 2))
        self._set_toast(f"Velocidade de reprodução: {self.session.speed:.2f}×")

    # ------------------------------------------------------------------ draw

    def draw(self) -> None:
        canvas = self.canvas
        canvas.fill(COLOR_BG)
        pygame.draw.rect(canvas, COLOR_BG_GLOW, (0, 0, CANVAS_W, 150))
        if self.session.current is None:
            self._draw_empty(canvas)
        else:
            self._draw_header(canvas)
            self._draw_fingers(canvas)
            self._draw_agents(canvas)
            self._draw_policy_panel(canvas)
            self._draw_events_panel(canvas)
        if self.session.current is not None and self.session.current.paused:
            self._draw_paused(canvas)
        self._draw_buttons(canvas)
        self._present()

    def _present(self) -> None:
        width, height = self.ui_config.width, self.ui_config.height
        if (width, height) == (CANVAS_W, CANVAS_H):
            self.screen.blit(self.canvas, (0, 0))
        else:
            scaled = pygame.transform.smoothscale(self.canvas, (width, height))
            self.screen.blit(scaled, (0, 0))

    def _draw_empty(self, canvas: pygame.Surface) -> None:
        draw_text(
            canvas,
            self.fonts["title"],
            "STOP — cinco agentes",
            COLOR_TEXT,
            (CANVAS_W // 2, 300),
            "center",
        )
        draw_text(
            canvas,
            self.fonts["body"],
            "Nenhuma rodada em andamento.",
            COLOR_MUTED,
            (CANVAS_W // 2, 340),
            "center",
        )

    def _draw_header(self, canvas: pygame.Surface) -> None:
        assert self.session.current is not None
        elapsed = self.session.current.elapsed
        draw_text(
            canvas,
            self.fonts["title"],
            "STOP",
            COLOR_ACCENT,
            (MARGIN, 14),
        )
        draw_text(
            canvas,
            self.fonts["subtitle"],
            "adedonha • 5 agentes • Q-learning tabular",
            COLOR_MUTED,
            (MARGIN + 104, 25),
        )
        draw_text(
            canvas,
            self.fonts["tiny"],
            f"regra: {self.sim.scoring_label}",
            COLOR_GOLD,
            (MARGIN, 46),
        )
        round_text = f"Rodada {self.session.current_round_number:02d}/{self.session.rounds_total}"
        draw_text(
            canvas,
            self.fonts["round"],
            round_text,
            COLOR_TEXT,
            (CANVAS_W // 2, 18),
            "midtop",
        )
        timer = (
            f"t = {fmt_number(elapsed)} s  /  T_max = "
            f"{fmt_number(self.sim.max_round_time)} s"
        )
        draw_text(
            canvas,
            self.fonts["small"],
            timer,
            COLOR_MUTED,
            (CANVAS_W - MARGIN, 22),
            "topright",
        )
        draw_text(
            canvas,
            self.fonts["small"],
            f"velocidade {fmt_number(self.session.speed, 2)}×",
            COLOR_ACCENT if not self.session.current.paused else COLOR_GOLD,
            (CANVAS_W - MARGIN, 42),
            "topright",
        )
        progress = (
            min(1.0, elapsed / self.sim.max_round_time)
            if self.sim.max_round_time
            else 0
        )
        bar_rect = pygame.Rect(MARGIN, 61, CANVAS_W - 2 * MARGIN, 3)
        pygame.draw.rect(canvas, COLOR_BORDER, bar_rect, border_radius=2)
        fill_rect = pygame.Rect(bar_rect.x, bar_rect.y, int(bar_rect.w * progress), 3)
        pygame.draw.rect(canvas, COLOR_ACCENT, fill_rect, border_radius=2)
        if self.session.match_over:
            best = max(self.session.victory_points.values())
            if self.session.match_winner is not None:
                match_text = (
                    f"PARTIDA ENCERRADA — vencedor: {self.session.match_winner} "
                    f"({fmt_points(best)} pontos)"
                )
                match_color = COLOR_GOLD
            else:
                leaders = ", ".join(self.session.match_leaders)
                match_text = (
                    f"PARTIDA ENCERRADA — empate na liderança: {leaders} "
                    f"({fmt_points(best)} pontos)"
                )
                match_color = COLOR_ACCENT
            draw_text(
                canvas,
                self.fonts["tiny"],
                match_text,
                match_color,
                (CANVAS_W // 2, 44),
                "midtop",
            )
        elif self.session.current.completed:
            draw_text(
                canvas,
                self.fonts["tiny"],
                "rodada encerrada — pressione N para avançar",
                COLOR_GOLD,
                (CANVAS_W // 2, 46),
                "midtop",
            )

    def _draw_fingers(self, canvas: pygame.Surface) -> None:
        assert self.session.current is not None
        result = self.session.current.result
        rect = pygame.Rect(MARGIN, 78, CANVAS_W - 2 * MARGIN, 116)
        panel(canvas, rect)
        draw_text(
            canvas,
            self.fonts["panel_title"],
            "SORTEIO DA LETRA",
            COLOR_ACCENT,
            (rect.x + 16, rect.y + 10),
        )
        draw_text(
            canvas,
            self.fonts["tiny"],
            "cada agente mostra 0–5 dedos; soma 0 refaz o sorteio",
            COLOR_MUTED,
            (rect.x + 200, rect.y + 13),
        )
        if result.finger_redraws:
            draw_text(
                canvas,
                self.fonts["tiny"],
                f"novo sorteio ×{result.finger_redraws}",
                COLOR_GOLD,
                (rect.x + 200, rect.y + 28),
            )

        card_w, gap = 168, 9
        start_x = rect.x + 16
        for index, agent in enumerate(AGENT_IDS):
            fingers = result.fingers[agent]
            card = pygame.Rect(
                start_x + index * (card_w + gap), rect.y + 34, card_w, 70
            )
            selected = agent == "A"
            fill = COLOR_ROW_A if selected else COLOR_PANEL_ALT
            border = COLOR_ACCENT if selected else COLOR_BORDER
            panel(canvas, card, fill=fill, border=border, radius=9)
            draw_text(
                canvas,
                self.fonts["body_bold"],
                agent,
                COLOR_ACCENT if selected else COLOR_TEXT,
                (card.x + 10, card.y + 7),
            )
            draw_text(
                canvas,
                self.fonts["finger"],
                str(fingers),
                COLOR_TEXT,
                (card.x + 44, card.y + 18),
                "midleft",
            )
            draw_text(
                canvas,
                self.fonts["tiny"],
                "dedos",
                COLOR_MUTED,
                (card.x + 72, card.y + 24),
            )
            for dot in range(5):
                center = (card.x + 16 + dot * 14, card.y + 51)
                color = COLOR_ACCENT if dot < fingers else COLOR_BORDER
                pygame.draw.circle(canvas, color, center, 4)

        sum_x = rect.x + 930
        draw_text(
            canvas,
            self.fonts["tiny"],
            "SOMA",
            COLOR_MUTED,
            (sum_x + 40, rect.y + 34),
            "midtop",
        )
        draw_text(
            canvas,
            self.fonts["big"],
            f"Σ = {result.finger_sum}",
            COLOR_TEXT,
            (sum_x + 40, rect.y + 54),
            "midtop",
        )
        draw_text(
            canvas,
            self.fonts["tiny"],
            f"({result.finger_sum} − 1) mod 26",
            COLOR_MUTED,
            (sum_x + 40, rect.y + 80),
            "midtop",
        )
        arrow_x = sum_x + 105
        pygame.draw.polygon(
            canvas,
            COLOR_BORDER,
            [
                (arrow_x, rect.y + 54),
                (arrow_x + 18, rect.y + 68),
                (arrow_x, rect.y + 82),
            ],
        )
        letter_rect = pygame.Rect(rect.x + 1080, rect.y + 20, 136, 86)
        panel(canvas, letter_rect, fill=(34, 51, 78), border=COLOR_ACCENT, radius=12)
        draw_text(
            canvas,
            self.fonts["tiny"],
            "LETRA",
            COLOR_MUTED,
            (letter_rect.centerx, letter_rect.y + 4),
            "midtop",
        )
        draw_text(
            canvas,
            self.fonts["letter"],
            result.letter,
            COLOR_GOLD,
            (letter_rect.centerx, letter_rect.y + 14),
            "midtop",
        )

    def _draw_agents(self, canvas: pygame.Surface) -> None:
        assert self.session.current is not None
        playback = self.session.current
        result = playback.result
        elapsed = playback.elapsed
        round_over = playback.completed
        rect = pygame.Rect(MARGIN, 202, CANVAS_W - 2 * MARGIN, 308)
        panel(canvas, rect)

        draw_text(
            canvas,
            self.fonts["panel_title"],
            "PALAVRAS CONCLUÍDAS E PLACAR",
            COLOR_ACCENT,
            (rect.x + 16, rect.y + 10),
        )
        if round_over:
            if result.stop_callers:
                stop_text = "STOP: " + ", ".join(result.stop_callers)
            else:
                stop_text = "Limite de tempo atingido"
            draw_text(
                canvas,
                self.fonts["small"],
                f"{stop_text}  •  fim em t = {fmt_number(result.duration)} s",
                COLOR_RED,
                (rect.right - 16, rect.y + 12),
                "topright",
            )
        else:
            draw_text(
                canvas,
                self.fonts["small"],
                "em andamento — palavras pendentes não são exibidas",
                COLOR_MUTED,
                (rect.right - 16, rect.y + 12),
                "topright",
            )

        col_agent = rect.x + 24
        col_words = rect.x + 108
        col_count = rect.x + 760
        col_score = rect.x + 820
        col_vp = rect.x + 930
        col_status = rect.x + 1020
        header_y = rect.y + 37
        for x, label in (
            (col_agent, "AGENTE"),
            (col_words, "PALAVRAS"),
            (col_count, "Nº"),
            (col_score, "PONTOS"),
            (col_vp, "PTS VIT."),
            (col_status, "SITUAÇÃO"),
        ):
            draw_text(
                canvas,
                self.fonts["tiny"],
                label,
                COLOR_MUTED,
                (x, header_y),
            )

        visible = result.words_visible_at(elapsed)
        rows_top = rect.y + 54
        row_h = 47
        row_gap = 3
        for index, agent in enumerate(AGENT_IDS):
            row = pygame.Rect(
                rect.x + 14,
                rows_top + index * (row_h + row_gap),
                rect.w - 28,
                row_h,
            )
            is_winner = round_over and result.winner == agent
            is_tie_leader = round_over and result.is_tie and agent in result.leaders
            is_a = agent == "A"
            fill = COLOR_ROW
            border = COLOR_BORDER
            if is_winner:
                fill = (48, 44, 31)
                border = COLOR_GOLD
            elif is_tie_leader:
                fill = (31, 46, 66)
                border = COLOR_ACCENT
            elif is_a:
                fill = COLOR_ROW_A
            panel(canvas, row, fill=fill, border=border, radius=8)
            if is_a:
                pygame.draw.rect(
                    canvas,
                    COLOR_ACCENT,
                    (row.x, row.y + 6, 3, row.h - 12),
                    border_radius=2,
                )
            draw_text(
                canvas,
                self.fonts["agent"],
                agent,
                COLOR_ACCENT if is_a else COLOR_TEXT,
                (col_agent, row.centery),
                "midleft",
            )
            words = [record.word for record in visible[agent]]
            words_text = " · ".join(words) if words else "—"
            word_color = COLOR_TEXT if words else COLOR_MUTED
            max_width = col_count - col_words - 18
            lines = wrap_text(self.fonts["body"], words_text, max_width, max_lines=2)
            if not lines:
                lines = ["—"]
            start_y = row.centery - (len(lines) - 1) * 8
            for line_index, line in enumerate(lines):
                draw_text(
                    canvas,
                    self.fonts["body"],
                    line,
                    word_color if line_index == 0 else COLOR_MUTED,
                    (col_words, start_y + line_index * 17),
                    "midleft",
                )
            draw_text(
                canvas,
                self.fonts["body_bold"],
                f"{len(words)}/5",
                COLOR_TEXT,
                (col_count, row.centery),
                "midleft",
            )
            score_text = str(result.scores[agent]) if round_over else "—"
            draw_text(
                canvas,
                self.fonts["score"],
                score_text,
                COLOR_GOLD if round_over and is_winner else COLOR_TEXT,
                (col_score, row.centery),
                "midleft",
            )
            round_points = result.victory_points[agent]
            draw_text(
                canvas,
                self.fonts["score"],
                fmt_points(self.session.victory_points[agent]),
                COLOR_GOLD if is_winner else COLOR_TEXT,
                (col_vp, row.centery),
                "midleft",
            )
            if round_over:
                if result.outcome_for(agent).value == "win":
                    outcome_text = f"STOP · VENCEU {fmt_points(round_points)}"
                    outcome_color = COLOR_GOLD
                elif result.outcome_for(agent).value == "tie":
                    outcome_text = "STOP · EMPATE 0"
                    outcome_color = COLOR_ACCENT
                else:
                    outcome_text = f"STOP · DERROTA {fmt_points(round_points)}"
                    outcome_color = COLOR_RED if round_points < 0 else COLOR_MUTED
                if agent not in result.stop_callers:
                    outcome_text = outcome_text.replace("STOP · ", "")
                draw_text(
                    canvas,
                    self.fonts["tiny"],
                    outcome_text,
                    outcome_color,
                    (col_status, row.centery),
                    "midleft",
                )

    def _latest_decision(
        self, result: RoundResult, elapsed: float
    ) -> DecisionRecord | None:
        candidates = [
            decision for decision in result.decisions if decision.time <= elapsed + 1e-9
        ]
        return candidates[-1] if candidates else None

    def _draw_policy_panel(self, canvas: pygame.Surface) -> None:
        assert self.session.current is not None
        playback = self.session.current
        result = playback.result
        elapsed = playback.elapsed
        rect = pygame.Rect(MARGIN, 522, 590, 202)
        panel(canvas, rect)
        draw_text(
            canvas,
            self.fonts["panel_title"],
            "POLÍTICA DE A",
            COLOR_ACCENT,
            (rect.x + 16, rect.y + 10),
        )
        training = (
            self.q_metadata.get("training", {})
            if isinstance(self.q_metadata, dict)
            else {}
        )
        lines: list[tuple[str, tuple[int, int, int]]] = []
        lines.append((f"nesta rodada: {result.a_policy_mode}", COLOR_TEXT))
        lines.append((f"regra: {self.sim.scoring_label}", COLOR_GOLD))
        if self.session.mode == "learned":
            lines.append(
                (
                    f"ε de execução: 0,000  •  γ = {fmt_number(float(training.get('gamma', 1.0)), 2)}  •  desempate aleatório",
                    COLOR_MUTED,
                )
            )
            episodes = training.get("episodes", "—")
            epsilon_final = training.get("epsilon_final")
            epsilon_text = (
                fmt_number(float(epsilon_final), 3)
                if isinstance(epsilon_final, (int, float))
                else "—"
            )
            table_text = "sem tabela Q"
            if self.q_table is not None:
                table_text = (
                    f"Q {self.q_table.visited_states}/{self.sim.num_states} estados"
                )
            lines.append(
                (
                    f"treino: {episodes} episódios  •  ε final = {epsilon_text}  •  {table_text}",
                    COLOR_MUTED,
                )
            )
        else:
            lines.append(("A usa STOP sorteado no início, como B–E.", COLOR_MUTED))
            if self.q_table is not None:
                lines.append(
                    (
                        f"tabela Q disponível: {self.q_table.visited_states}/{self.sim.num_states} estados",
                        COLOR_MUTED,
                    )
                )
        visible = result.words_visible_at(elapsed)
        state = public_state(self.sim, min(elapsed, result.duration), visible)
        lines.append(
            (
                f"estado público: faixa {state.time_bucket}, A={state.a_words}, max op={state.max_opp_words}",
                COLOR_TEXT,
            )
        )
        latest = self._latest_decision(result, elapsed)
        if latest is not None:
            q_text = ""
            if latest.q_values is not None:
                q_text = (
                    f"  •  Q=(ESPERAR {fmt_number(latest.q_values[0], 2)}, "
                    f"STOP {fmt_number(latest.q_values[1], 2)})"
                )
            color = COLOR_GREEN if latest.action is Action.WAIT else COLOR_RED
            lines.append(
                (
                    f"decisão t={fmt_number(latest.time)}: {latest.action.value}{q_text}",
                    color,
                )
            )
        elif result.decisions:
            lines.append(("aguardando a próxima decisão de A…", COLOR_MUTED))
        else:
            lines.append(("sem decisões em ticks nesta rodada.", COLOR_MUTED))

        y = rect.y + 35
        for text, color in lines[:6]:
            draw_text(canvas, self.fonts["small"], text, color, (rect.x + 16, y))
            y += 23

        next_text = f"próxima rodada: {self.session.mode_label}"
        if self.session.match_over:
            next_text = "partida encerrada — R reinicia"
        draw_text(
            canvas,
            self.fonts["tiny"],
            next_text,
            COLOR_ACCENT,
            (rect.right - 16, rect.bottom - 16),
            "bottomright",
        )

    def _draw_events_panel(self, canvas: pygame.Surface) -> None:
        assert self.session.current is not None
        playback = self.session.current
        result = playback.result
        elapsed = playback.elapsed
        rect = pygame.Rect(626, 522, 630, 202)
        panel(canvas, rect)
        draw_text(
            canvas,
            self.fonts["panel_title"],
            "LINHA DO TEMPO  ·  ANÁLISE DA INTERFACE",
            COLOR_ACCENT,
            (rect.x + 16, rect.y + 10),
        )
        visible = result.words_visible_at(elapsed)
        events: list[tuple[float, str, tuple[int, int, int]]] = []
        for agent in AGENT_IDS:
            for record in visible[agent]:
                count = sum(
                    1 for item in visible[agent] if item.time <= record.time + 1e-9
                )
                events.append(
                    (
                        record.time,
                        f"{agent} concluiu “{record.word}”  ({count}/5)",
                        COLOR_TEXT if agent != "A" else COLOR_ACCENT,
                    )
                )
        events.sort(key=lambda item: item[0])
        y = rect.y + 36
        if not events:
            draw_text(
                canvas,
                self.fonts["small"],
                "nenhuma palavra concluída ainda…",
                COLOR_MUTED,
                (rect.x + 16, y),
            )
            y += 22
        for event_time, text, color in events[-5:]:
            draw_text(
                canvas,
                self.fonts["small"],
                f"t={fmt_number(event_time)}  {text}",
                color,
                (rect.x + 16, y),
            )
            y += 20

        if playback.completed:
            y += 4
            if self.session.match_over:
                best = max(self.session.victory_points.values())
                if self.session.match_winner is not None:
                    match_text = (
                        f"Partida: vencedor {self.session.match_winner} "
                        f"({fmt_points(best)} pontos)"
                    )
                    match_color = COLOR_GOLD
                else:
                    match_text = (
                        "Partida: empate na liderança entre "
                        f"{', '.join(self.session.match_leaders)} "
                        f"({fmt_points(best)} pontos)"
                    )
                    match_color = COLOR_ACCENT
                draw_text(
                    canvas,
                    self.fonts["body_bold"],
                    match_text,
                    match_color,
                    (rect.x + 16, y),
                )
                y += 24
            if result.discarded:
                discarded = "  •  ".join(
                    f"{item.agent}: {item.word}" for item in result.discarded
                )
                lines = wrap_text(
                    self.fonts["tiny"],
                    f"descartadas no STOP (UI): {discarded}",
                    rect.w - 32,
                    max_lines=2,
                )
                for line in lines:
                    draw_text(
                        canvas,
                        self.fonts["tiny"],
                        line,
                        COLOR_RED,
                        (rect.x + 16, y),
                    )
                    y += 15
            else:
                draw_text(
                    canvas,
                    self.fonts["tiny"],
                    "nenhuma palavra pendente no encerramento.",
                    COLOR_MUTED,
                    (rect.x + 16, y),
                )

    def _draw_buttons(self, canvas: pygame.Surface) -> None:
        assert self.session.current is not None
        current = self.session.current
        if current.completed:
            pause_label = "Pausar"
        else:
            pause_label = "Iniciar" if current.paused else "Pausar"
        if self.session.match_over:
            next_label = "Fim"
        elif current.completed:
            next_label = "Próxima"
        else:
            next_label = "Concluir"
        policy_label = (
            "A: Aprendido" if self.session.mode == "learned" else "A: Aleatório"
        )
        specs = [
            ("pause", 88, pause_label, not current.completed),
            ("next", 98, next_label, not self.session.match_over),
            ("restart", 94, "Reiniciar", True),
            ("policy", 128, policy_label, True),
            ("speed_down", 36, "−", True),
            ("speed_label", 74, f"{fmt_number(self.session.speed, 2)}×", False),
            ("speed_up", 36, "+", True),
            ("quit", 66, "Sair", True),
        ]
        hint = (
            "ESPAÇO pausa/continua  •  N conclui/avança  •  R reinicia  •  "
            "P alterna A  •  +/− velocidade  •  ESC sai"
        )
        if self.toast_timer > 0 and self.toast:
            hint = self.toast
            hint_color = COLOR_GOLD
        else:
            hint_color = COLOR_MUTED
        draw_text(
            canvas,
            self.fonts["tiny"],
            hint,
            hint_color,
            (MARGIN, 727),
        )

        x = MARGIN
        y = 745
        self.buttons = []
        for action, width, label, enabled in specs:
            rect = pygame.Rect(x, y, width, 32)
            if action == "speed_label":
                panel(canvas, rect, fill=COLOR_PANEL_ALT, border=COLOR_BORDER, radius=7)
                draw_text(
                    canvas,
                    self.fonts["tiny"],
                    label,
                    COLOR_TEXT,
                    rect.center,
                    "center",
                )
            else:
                fill = COLOR_PANEL_ALT if enabled else (21, 27, 42)
                border = COLOR_ACCENT_DARK if enabled else COLOR_BORDER
                panel(canvas, rect, fill=fill, border=border, radius=7)
                draw_text(
                    canvas,
                    self.fonts["button"],
                    label,
                    COLOR_TEXT if enabled else COLOR_MUTED,
                    rect.center,
                    "center",
                )
                self.buttons.append(Button(action, rect, label, enabled))
            x += width + 7

    def _draw_paused(self, canvas: pygame.Surface) -> None:
        overlay = pygame.Surface((CANVAS_W, CANVAS_H), pygame.SRCALPHA)
        overlay.fill((5, 8, 15, 150))
        canvas.blit(overlay, (0, 0))
        draw_text(
            canvas,
            self.fonts["title"],
            "PAUSADO",
            COLOR_GOLD,
            (CANVAS_W // 2, CANVAS_H // 2),
            "center",
        )
        draw_text(
            canvas,
            self.fonts["small"],
            "ESPAÇO continua • N conclui a rodada atual",
            COLOR_TEXT,
            (CANVAS_W // 2, CANVAS_H // 2 + 34),
            "center",
        )


def run_ui(
    simulation: SimulationConfig,
    dataset: Dataset,
    ui_config: UIConfig,
    q_table: QTable | None = None,
    q_metadata: dict[str, Any] | None = None,
    seed: int | None = None,
    initial_mode: str = "learned",
    initial_speed: float | None = None,
) -> int:
    pygame.init()
    try:
        app = StopApp(
            simulation=simulation,
            dataset=dataset,
            ui_config=ui_config,
            q_table=q_table,
            q_metadata=q_metadata,
            seed=seed,
            initial_mode=initial_mode,
            initial_speed=initial_speed,
        )
        return app.run()
    finally:
        pygame.quit()
