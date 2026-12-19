from unittest.mock import Mock

import pytest

from lai import LaiError, recovery
from lai.proxy import Response


def test_api_up_broken_bundle(monkeypatch):
    client = Mock()
    monkeypatch.setattr(recovery, "Proxy", lambda url: client)
    client.request.side_effect = [
        Response(200, '{"service":"jarvis","ok":true}'),
        Response(200, '<div id="root"></div><script src="/assets/app.js"></script>'),
        Response(200, "<html>fallback</html>"),
    ]
    assert recovery.hud_checks() == {"jarvis": True, "HUD": True, "HUD assets": False}


def test_selective_restart(monkeypatch):
    app = Mock()
    restart = Mock()
    monkeypatch.setattr(recovery, "restart_unit", restart)
    status = dict.fromkeys(recovery.CORE, True)
    recovery.recover(app, status, False, True, False)
    restart.assert_not_called()
    status["HUD"] = False
    recovery.recover(app, status, False, True, False)
    restart.assert_called_once_with("lai-jarvis")
    app.service.stop.assert_not_called()


@pytest.mark.parametrize("body", ['{"running":[{"model":"deepseek"}]}', "{}", "malformed"])
def test_loaded_or_unknown_blocks_full_restart(body):
    app = Mock()
    app.proxy.running.return_value = Response(200, body)
    with pytest.raises(LaiError, match="interruption"):
        recovery.recover(app, {}, True, True, False)
    app.service.stop.assert_not_called()


def test_full_preview_and_recovery(monkeypatch, tmp_path):
    app = Mock()
    app.proxy.running.return_value = Response(200, '{"running":[]}')
    monkeypatch.setattr(recovery.paths, "SYSTEMD_USER_DIR", tmp_path)
    (tmp_path / "lai-opencode.service").touch()
    compose, restart = Mock(), Mock()
    monkeypatch.setattr(recovery.stack, "compose_run", compose)
    monkeypatch.setattr(recovery, "restart_unit", restart)
    recovery.recover(app, {}, True, False, False)
    compose.assert_not_called()
    restart.assert_not_called()
    app.service.stop.assert_not_called()
    targets = recovery.recover(app, {}, True, True, False)
    assert "opencode" in targets and "mcpo" not in targets
    app.service.start.assert_called_once()
    assert [c.args[0] for c in restart.call_args_list] == ["lai-opencode", "lai-jarvis"]
    assert [c.args[-1] for c in compose.call_args_list] == [["restart"], ["up", "-d"]]


def test_forced_jarvis_restart_preserves_proxy(monkeypatch):
    app = Mock()
    restart = Mock()
    monkeypatch.setattr(recovery, "restart_unit", restart)
    recovery.recover(app, dict.fromkeys(recovery.CORE, True), False, True, False, force_jarvis=True)
    restart.assert_called_once_with("lai-jarvis")
    app.service.stop.assert_not_called()
