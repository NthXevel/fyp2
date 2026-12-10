import os

import monitoring.bot_manager as bm


def test_stale_pid_of_another_process_is_not_treated_as_bot(tmp_path, monkeypatch):
    """A PID file pointing at some other live process (PID reuse) must not count as the bot."""
    pid_file = tmp_path / ".bot.pid"
    monkeypatch.setattr(bm, "_PID_FILE", pid_file)
    pid_file.write_text(str(os.getpid()))      # pytest itself: alive, but not run_bot.py

    assert bm.is_running() is False
    assert not pid_file.exists()               # stale file cleaned up

    pid_file.write_text(str(os.getpid()))
    ok, msg = bm.stop()                        # must NOT kill pytest
    assert ok is False and "stale" in msg
