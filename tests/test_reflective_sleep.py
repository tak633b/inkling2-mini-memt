"""Unit tests for Phase 4 Dual-Channel Reflective Sleep friction detection & helpers."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from inkling_memt.server_mlx import _detect_friction_signals, _extract_dialogue_for_sleep


class TestReflectiveSleep(unittest.TestCase):
    def test_detects_tool_error(self) -> None:
        msgs = [
            {"role": "user", "content": "テストを回して"},
            {"role": "tool", "name": "bash", "content": "Command exited with code 1\nSyntaxError: invalid syntax"},
        ]
        ev = _detect_friction_signals(msgs, loop_cnt=0, loop_sig="", last_user="テストを回して")
        self.assertEqual(len(ev), 1)
        self.assertIn("ツール失敗(bash)", ev[0])

    def test_detects_loop_breaker(self) -> None:
        msgs = [{"role": "user", "content": "進めて"}]
        ev = _detect_friction_signals(msgs, loop_cnt=2, loop_sig="bash:grep foo", last_user="進めて")
        self.assertTrue(any("ツールループ(2回)" in e for e in ev))

    def test_detects_user_pushback(self) -> None:
        msgs = [
            {"role": "user", "content": "説明して"},
            {"role": "assistant", "content": "長い説明..."},
            {"role": "user", "content": "長すぎるよ、もっと簡潔に要点だけ教えて"},
        ]
        ev = _detect_friction_signals(msgs, loop_cnt=0, loop_sig="", last_user="長すぎるよ、もっと簡潔に要点だけ教えて")
        self.assertEqual(len(ev), 1)
        self.assertIn("ユーザー指摘:", ev[0])
        self.assertIn("直前応答:", ev[0])

    def test_skips_normal_chat(self) -> None:
        msgs = [
            {"role": "user", "content": "こんにちは、今日は晴れだね"},
        ]
        ev = _detect_friction_signals(msgs, loop_cnt=0, loop_sig="", last_user="こんにちは、今日は晴れだね")
        self.assertEqual(ev, [])

    def test_extract_dialogue_skips_reflect_commands(self) -> None:
        msgs = [
            {"role": "user", "content": "おはよう"},
            {"role": "assistant", "content": "おはようございます"},
            {"role": "user", "content": "#reflect"},
            {"role": "assistant", "content": "Reflective Sleep 完了"},
            {"role": "user", "content": "反省して"},
        ]
        dlg = _extract_dialogue_for_sleep(msgs)
        self.assertEqual(len(dlg), 2)
        self.assertEqual(dlg[0], ("ユーザー", "おはよう"))


if __name__ == "__main__":
    unittest.main()
