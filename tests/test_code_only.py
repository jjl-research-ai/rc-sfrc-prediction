"""Synthetic input and HTTP checks; no research datasets or trained models."""
from functools import partial
import http.client
import json
import math
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import pandas as pd

import app
from rc_sfrc.assets import MissingAssetsError, runtime_ready
from rc_sfrc.io import read_input_csv, prediction_csv
from rc_sfrc.prediction import predict, predict_source, prepare_sfrc

ROW = dict(b_mm=150, d_mm=250, a_over_d=3, fc_MPa=40,
           rho_pct=2, Vf_pct=1, AR=60)


class InputTests(unittest.TestCase):
    def test_percentage_units_and_missing_strengths(self):
        result = prepare_sfrc(pd.DataFrame([ROW]), 'Group2').iloc[0]
        ri = 0.6
        self.assertAlmostEqual(result.RI, ri)
        self.assertAlmostEqual(result.fsp_MPa,
            (0.63 + 0.288 * ri) * math.sqrt((40 - 1.02 * ri) / (0.84 + 0.046 * ri)) + 0.052 * ri)
        self.assertAlmostEqual(result.fr_MPa, 0.625 * math.sqrt(40) * (1 + ri))
        self.assertFalse(result.fsp_observed)

    def test_measured_strengths_are_preserved(self):
        result = prepare_sfrc(pd.DataFrame([dict(ROW, fsp_MPa=4.2, fr_MPa=6.3)]), 'Group2').iloc[0]
        self.assertEqual((result.fsp_MPa, result.fr_MPa), (4.2, 6.3))
        self.assertEqual(result.fsp_MPa_origin, 'measured')

    def test_group1_does_not_complete_tensile_strengths(self):
        result = prepare_sfrc(pd.DataFrame([ROW]), 'Group1').iloc[0]
        self.assertTrue(pd.isna(result.fsp_MPa))
        self.assertEqual(result.fsp_MPa_origin, 'not_used')

    def test_invalid_measurements_are_rejected(self):
        for change in [dict(b_mm=0), dict(a_over_d=1.9), dict(Vf_pct=101),
                       dict(fc_MPa=True), dict(AR=float('inf')), dict(fsp_MPa=-1)]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                prepare_sfrc(pd.DataFrame([dict(ROW, **change)]), 'Group2')

    def test_csv_rejects_duplicate_headers_and_ragged_rows(self):
        for text in ['b_mm,b_mm\n150,250\n', 'b_mm,d_mm\n150\n']:
            with self.subTest(text=text), self.assertRaises(ValueError):
                read_input_csv(text)

    def test_csv_roundtrip_and_formula_escaping(self):
        text = prediction_csv(pd.DataFrame([dict(ROW, label='=1+1')]))
        restored = read_input_csv(text)
        self.assertEqual(restored.label.iloc[0], "'=1+1")
        self.assertEqual(prepare_sfrc(restored, 'Group2').b_mm.iloc[0], 150)

    def test_no_models_means_no_prediction(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertFalse(runtime_ready(root))
            with self.assertRaises(MissingAssetsError):
                predict(pd.DataFrame([ROW]), root=root)
            with self.assertRaises(MissingAssetsError):
                predict_source(pd.DataFrame([ROW]), root=root)


class NoAssetsAPITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        root = Path(cls.directory.name)
        cls.patches = [patch.object(app, 'predict', partial(predict, root=root)),
                       patch.object(app, 'predict_source', partial(predict_source, root=root)),
                       patch.object(app, 'runtime_ready', partial(runtime_ready, root=root))]
        for patcher in cls.patches:
            patcher.start()
        cls.server = app.make_server(0)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.thread.join()
        cls.server.server_close()
        for patcher in reversed(cls.patches):
            patcher.stop()
        cls.directory.cleanup()

    def request(self, method, path, body=None, headers=None):
        connection = http.client.HTTPConnection('127.0.0.1', self.server.server_port, timeout=5)
        try:
            connection.request(method, path, body=body, headers=headers or {})
            response = connection.getresponse()
            return response.status, response.read().decode('utf-8')
        finally:
            connection.close()

    def post(self, payload):
        status, text = self.request('GET', '/api/session')
        self.assertEqual(status, 200)
        token = json.loads(text)['token']
        status, text = self.request('POST', '/api/predict', json.dumps(payload),
            {'Content-Type': 'application/json', 'X-Session-Token': token})
        return status, json.loads(text)

    def test_session_reports_assets_unavailable(self):
        status, text = self.request('GET', '/api/session')
        self.assertEqual(status, 200)
        self.assertFalse(json.loads(text)['assets_ready'])

    def test_example_is_display_only(self):
        status, text = self.request('GET', '/api/session')
        self.assertEqual(status, 200)
        saved = json.loads(text)['example']
        self.assertEqual(saved['training_rows'], dict(rc=794, sfrc=227))
        self.assertEqual(saved['options'], dict(mode='sfrc', group='Group2', target='Vu_kN',
                                               variant='HTL', family='XGB', source_mode='auto'))
        self.assertEqual(saved['inputs'], dict(b_mm=200, d_mm=350, a_over_d=3, fc_MPa=40,
                                               rho_pct=2, Vf_pct=1, AR=65, fsp_MPa=3, fr_MPa=4))
        output = saved['outputs']
        self.assertEqual((output['source_family'], output['model'], output['output_unit']),
                         ('ET', 'HTL-XGB', 'kN'))
        self.assertEqual((round(output['source_pred'], 2), round(output['predicted'], 2)),
                         (111.27, 232.69))
        status, body = self.post(dict(rows=[saved['inputs']], options=saved['options']))
        self.assertEqual(status, 503)
        self.assertNotIn('rows', body)

    def test_gui_resources_load_without_assets(self):
        for path in ['/', '/app.js', '/style.css']:
            with self.subTest(path=path):
                status, text = self.request('GET', path)
                self.assertEqual(status, 200)
                self.assertTrue(text)

    def test_target_and_source_routes_report_missing_assets(self):
        for options in [dict(variant='TO'), dict(variant='HTL'),
                        dict(mode='source', target='Vu_kN'),
                        dict(mode='source', target='tau_u_MPa')]:
            with self.subTest(options=options):
                status, data = self.post(dict(rows=[ROW], options=options))
                self.assertEqual(status, 503)
                self.assertIn('not included', data['error'])
                self.assertNotIn('rows', data)

    def test_manual_source_does_not_bypass_missing_models(self):
        status, data = self.post(dict(rows=[dict(ROW, source_pred=70, source_unit='kN')],
                                     options=dict(source_mode='manual')))
        self.assertEqual(status, 503)
        self.assertNotIn('rows', data)

    def test_invalid_target_and_source_options_are_rejected(self):
        for options in [dict(family='ET'), dict(variant='TO', source_mode='manual')]:
            with self.subTest(options=options):
                status, _ = self.post(dict(rows=[ROW], options=options))
                self.assertEqual(status, 400)

    def test_malformed_csv_is_rejected_before_prediction(self):
        status, _ = self.post(dict(csv='b_mm,b_mm\n150,250\n'))
        self.assertEqual(status, 400)

    def test_session_token_is_required(self):
        status, _ = self.request('POST', '/api/predict', '{}', {'Content-Type': 'application/json'})
        self.assertEqual(status, 403)


if __name__ == '__main__':
    unittest.main()
