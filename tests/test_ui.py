from __future__ import annotations

import pytest

pygame = pytest.importorskip("pygame")

from stop_sim.config import UIConfig
from stop_sim.qlearning import QTable
from stop_sim.ui import CANVAS_H, CANVAS_W, StopApp


@pytest.fixture
def ui_app(monkeypatch, simulation, dataset):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    pygame.init()
    app = StopApp(
        simulation=simulation,
        dataset=dataset,
        ui_config=UIConfig(width=CANVAS_W, height=CANVAS_H, fps=30, playback_speed=8.0),
        q_table=QTable(simulation),
        seed=77,
        initial_mode="random",
        initial_speed=8.0,
    )
    try:
        yield app
    finally:
        pygame.quit()


def test_ui_can_draw_headless(ui_app, tmp_path):
    ui_app.session.skip_round()
    ui_app.draw()
    pygame.display.flip()
    output = tmp_path / "ui.png"
    pygame.image.save(ui_app.canvas, output)
    assert output.exists() and output.stat().st_size > 10_000
    assert ui_app.canvas.get_size() == (CANVAS_W, CANVAS_H)
    assert ui_app.buttons


def test_ui_controls_are_available(ui_app):
    ui_app.draw()
    actions = {button.action for button in ui_app.buttons}
    assert {
        "pause",
        "next",
        "restart",
        "policy",
        "speed_down",
        "speed_up",
        "quit",
    } <= actions
    ui_app._handle_key(pygame.K_SPACE)
    assert ui_app.session.current.paused is True
    ui_app._handle_key(pygame.K_SPACE)
    assert ui_app.session.current.paused is False
    ui_app._handle_key(pygame.K_p)
    assert ui_app.session.mode == "learned"
    old_speed = ui_app.session.speed
    ui_app._handle_key(pygame.K_PLUS)
    assert ui_app.session.speed > old_speed
    ui_app._handle_key(pygame.K_MINUS)
    assert ui_app.session.speed == pytest.approx(old_speed)
    ui_app._handle_key(pygame.K_n)
    ui_app.draw()
    ui_app._handle_key(pygame.K_r)
    assert ui_app.session.rounds_completed == 0
    ui_app.draw()
