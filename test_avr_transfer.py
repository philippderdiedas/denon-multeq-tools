import argparse
import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import Mock, call, patch

import avr_transfer as transfer
import meq_protocol as protocol


def fixture():
    ady = {
        "interfaceVersion": "00.08", "targetModelName": "Denon AVR-X1700H",
        "ampAssignInfo": "00", "enTargetCurveType": 2,
        "detectedChannels": [{
            "commandId": "FL", "channelReport": {"enSpeakerConnect": 2},
            "customDistance": "3,12", "customLevel": "-2.25",
            "customCrossover": "12",
        }],
    }
    state = {
        "info": {"Ifver": "00.08", "EQType": "MultEQXT", "DType": "FixedA"},
        "status": {"AssignBin": "00", "ChSetup": [{"FL": "S"}]},
        "telnet": {
            "SPPR ?": ["SPPR 1"], "SSSDE ?": ["SSSDEFL 0403"],
            "SSLEV ?": ["SSLEVFL 465"], "SSCFR ?": ["SSCFRFRO 150"],
            "SSSPC ?": ["SSSPCFRO SMA"],
        },
    }
    filters = {curve: {rate: {"ok": True, "raw": [0.5] + [0.0] * 511}
                       for rate in protocol.RATES} for curve in ("flat", "reference")}
    filters.update({"speakerSize": "Small", "cutoffHz": 178.0, "appDistanceM": 3.08,
                    "appLevelDb": -3.0, "flatDisplay": {"display61": [0.0] * 61},
                    "referenceDisplay": {"display61": [0.0] * 61}})
    return ady, state, Mock(compute_filters=Mock(return_value={"FL": filters}))


class TransferTests(unittest.TestCase):
    def test_request_includes_fields_and_rejects_bad_checksum(self):
        body = protocol.build_frame("GET_AVRSTS", '{"SpPreset":"1"}')
        reply = b"R" + body[1:-1]
        reply += bytes([sum(reply) & 0xFF])
        with patch.object(transfer.socket, "create_connection") as connect:
            sock = connect.return_value
            sock.recv.side_effect = [reply[:5], reply[5:], reply[:-1] + bytes([reply[-1] ^ 1])]
            cal = transfer.Calibration("receiver")
            self.assertEqual(cal.query("GET_AVRSTS"), {"SpPreset": "1"})
            sent = sock.sendall.call_args.args[0]
            self.assertEqual(json.loads(sent[18:-1])["SpPreset"], "?")
            with self.assertRaisesRegex(RuntimeError, "corrupt reply"):
                cal.query("GET_AVRSTS")

    def test_restore_custom_settings_and_verify_nondefault_curve(self):
        ady, state, backend = fixture()
        plan, filters, setting = transfer.build_plan(ady, state, backend, settings_source="ady")
        self.assertEqual(setting["Distance"], [("FL", 3.12)])
        self.assertEqual(setting["SpConfig"], [("FL", "S")])
        self.assertEqual(setting["ChLevel"], [("FL", -2.0)])
        self.assertEqual(setting["Crossover"], [("FL", "12")])
        self.assertEqual(transfer.verify_plan(plan, filters, "FixedA", target_curve_type=2), 6)
        del ady["detectedChannels"][0]["customCrossover"]
        _, _, setting = transfer.build_plan(ady, state, backend, settings_source="ady")
        self.assertEqual(setting["Crossover"], [("FL", "18")])

    def test_saved_settings_pick_the_apps_crossover_table_by_model(self):
        ady, state, backend = fixture()
        del ady["detectedChannels"][0]["customCrossover"]
        for model, expected in (("Denon AVR-X1400H", "20"), ("Marantz SR6014", "18")):
            ady["targetModelName"] = model
            _, _, setting = transfer.build_plan(ady, state, backend, settings_source="ady")
            self.assertEqual(setting["Crossover"], [("FL", expected)])
        ady["targetModelName"] = "Denon AVR-X1800H"
        with self.assertRaisesRegex(ValueError, "not implemented"):
            transfer.build_plan(ady, state, backend, settings_source="ady")
        ady["detectedChannels"][0]["customCrossover"] = "12"
        _, _, setting = transfer.build_plan(ady, state, backend, settings_source="ady")
        self.assertEqual(setting["Crossover"], [("FL", "12")])

    def test_receiver_crossover_uses_setdat_codes(self):
        self.assertEqual([protocol.crossover_code_from_hz(hz) for hz in (40, 80, 120, 180, 250)],
                         ["40", "80", "12", "18", "25"])

    def test_headphones_block_the_transfer_in_either_format(self):
        ady, state, backend = fixture()
        for flag in (True, "true"):
            state["status"]["HPPlug"] = flag
            with self.assertRaisesRegex(ValueError, "unplug headphones"):
                transfer.build_plan(ady, state, backend)

    def test_receiver_settings_remain_default(self):
        ady, state, backend = fixture()
        _, _, setting = transfer.build_plan(ady, state, backend)
        self.assertEqual(setting["Distance"], [("FL", 4.03)])
        self.assertEqual(setting["ChLevel"], [("FL", -3.5)])
        self.assertEqual(setting["Crossover"], [("FL", "15")])

    def test_plan_refuses_inactive_preset_without_writing(self):
        ady, state, _ = fixture()
        args = argparse.Namespace(file="test.ady", host="receiver", port=1256, preset=2,
                                  state=None, settings="receiver")
        with patch.object(transfer, "load_ady", return_value=ady), \
                patch.object(transfer, "read_state", return_value=state), \
                patch.object(transfer, "select_preset") as select:
            with self.assertRaisesRegex(ValueError, "preset 1 is active"):
                transfer.cmd_plan(args)
            select.assert_not_called()

    def test_send_restores_selection_after_preflight_failure(self):
        ady, state, backend = fixture()
        args = argparse.Namespace(file="test.ady", host="receiver", port=1256, preset=2,
                                  yes=True, settings="receiver", backend="test", experimental=False)
        with patch.object(transfer, "load_ady", return_value=ady), \
                patch.object(transfer, "load_backend", return_value=backend), \
                patch.object(transfer, "telnet", return_value=state["telnet"]), \
                patch.object(transfer, "read_state", return_value=state), \
                patch.object(transfer, "select_preset") as select, \
                patch.object(transfer, "send_plan") as send, redirect_stderr(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "expected preset 2"):
                transfer.cmd_send(args)
            self.assertEqual(select.call_args_list, [call("receiver", 2), call("receiver", 1)])
            send.assert_not_called()

    def test_failed_enter_attempt_still_exits_calibration_mode(self):
        enter = protocol.build_frame("ENTER_AUDY")
        with patch.object(transfer, "Calibration") as connection, \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            cal = connection.return_value
            cal.send.side_effect = [RuntimeError("ACK was lost"), None]
            with self.assertRaisesRegex(RuntimeError, "ACK was lost"):
                transfer.send_plan("receiver", 1256, [("ENTER_AUDY", enter, 0)])
            self.assertEqual(cal.send.call_args_list, [
                call(enter, "ENTER_AUDY"), call(protocol.build_frame("EXIT_AUDMD"), "EXIT_AUDMD"),
            ])
            cal.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
