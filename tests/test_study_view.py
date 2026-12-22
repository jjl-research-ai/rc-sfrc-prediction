"""Loopback checks for the study view using only temporary synthetic inputs."""
import csv
from html.parser import HTMLParser
from http.client import HTTPConnection
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest

import joblib
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor

import app
from rc_sfrc.preprocessing import BASE, FIBER, TENSILE, sha


class FamilyOptions(HTMLParser):
    """Collect only target family values. ET is a valid source model."""
    def __init__(self):
        super().__init__()
        self.values = []
        self.in_family = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == 'select':
            self.in_family = attrs.get('id') == 'family'
        elif tag == 'option' and self.in_family:
            self.values.append(attrs.get('value'))

    def handle_endtag(self, tag):
        if tag == 'select':
            self.in_family = False


class StudyViewTests(unittest.TestCase):
    options = dict(group='Group2', target='Vu_kN', variant='TO', family='RF')
    beam = dict(b_mm=150, d_mm=250, a_over_d=3, fc_MPa=40, rho_pct=2,
                Vf_pct=1, AR=60, fsp_MPa=4.5, fr_MPa=6.5)

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        server = app.make_server(0, root=self.root)
        self.addCleanup(server.server_close)
        thread = Thread(target=server.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        self.port = server.server_port

    def request(self, path, *, payload=None, token=None, status=200):
        conn = HTTPConnection('127.0.0.1', self.port, timeout=5)
        try:
            if payload is None:
                conn.request('GET', path)
            else:
                conn.request('POST', path, json.dumps(payload),
                             {'Content-Type': 'application/json', 'X-Session-Token': token})
            response = conn.getresponse()
            text = response.read().decode('utf-8')
            self.assertEqual(response.status, status, (path, text[:200]))
            return text
        finally:
            conn.close()

    def test_default_view_and_workspace(self):
        page = self.request('/')
        self.assertEqual(page, self.request('/study'))
        self.assertIn('href="/workspace"', page)
        self.assertIn('id="target-name">HTL-XGB', page)
        self.assertIn('value="Group2" checked', page)
        self.assertIn('id="ri" for="Vf_pct AR">0.65', page)
        workspace = self.request('/workspace')
        self.assertIn('href="/study"', workspace)
        self.assertIn('id="batch-tab"', workspace)
        self.assertIn('id="source-tab"', workspace)

    def test_study_resources_and_target_families(self):
        page = self.request('/study')
        choices = FamilyOptions()
        choices.feed(page)
        self.assertEqual(choices.values, ['XGB', 'RF', 'GBT'])
        for path in ('/study.js', '/study.css'):
            with self.subTest(path=path):
                self.assertIn(path, page)
                self.assertTrue(self.request(path).strip())

    def test_no_bundled_fallback_or_et_target(self):
        session = json.loads(self.request('/api/session'))
        self.assertNotIn('example', session)  # Even an empty explicit run hides the example.
        self.assertFalse(session['assets_ready'])
        self.assertEqual(session['deployments'], [])
        self.assertEqual(session['source_families'], {})
        for family, status in [('RF', 503), ('ET', 400)]:
            with self.subTest(family=family):
                payload = dict(rows=[self.beam], options=dict(self.options, family=family))
                result = json.loads(self.request('/api/predict', payload=payload,
                                                 token=session['token'], status=status))
                self.assertIn('error', result)
                self.assertNotIn('rows', result)

    def install_source(self, rows):
        model = ExtraTreesRegressor(n_estimators=3, random_state=7)
        model.fit(pd.DataFrame(rows)[BASE], [50., 60.])
        path = self.root / 'models/RC_locked_Vu_kN.joblib'
        path.parent.mkdir()
        joblib.dump(model, path)
        digest = sha(path)
        lock = dict(state='LOCKED', features=BASE, selected_families={'Vu_kN': 'ET'},
                    models={'Vu_kN': digest})
        selection = self.root / 'source_selection/selection_lock.json'
        selection.parent.mkdir()
        selection.write_text(json.dumps(lock), encoding='utf-8')
        return digest

    def check_group2(self, variant):
        # With bootstrapping off, the forest reproduces both distinct training points.
        options = dict(self.options, variant=variant)
        features = BASE + FIBER + TENSILE
        rows = [self.beam, dict(self.beam, d_mm=300, Vf_pct=1.5)]
        training = [dict(rows[0], RI=0.6), dict(rows[1], RI=0.9)]
        source_hash = None
        if variant == 'HTL':
            source_hash = self.install_source(rows)
            features.append('source_pred')
            training[0]['source_pred'], training[1]['source_pred'] = 50., 60.
        matrix = [[row[name] for name in features] for row in training]
        model = RandomForestRegressor(n_estimators=3, bootstrap=False, random_state=7)
        model.fit(matrix, [70., 85.])
        deployment = self.root / 'deployment'
        path = deployment / f'models/Group2_Vu_kN_{variant}_RF.joblib'
        path.parent.mkdir(parents=True)
        joblib.dump(dict(features=features, context=options, model=model,
                         source_sha256=source_hash, training_domain={}), path)
        (deployment / 'model_hashes.json').write_text(
            json.dumps({path.name: sha(path)}), encoding='utf-8')

        session = json.loads(self.request('/api/session'))
        self.assertEqual(session['deployments'], [options])
        self.assertNotIn('example', session)
        # Form fields arrive as strings. Neither RI nor the RC estimate is supplied.
        payload = dict(rows=[{k: str(v) for k, v in row.items()} for row in rows],
                       options=dict(options, mode='sfrc', source_mode='auto'))
        result = json.loads(self.request('/api/predict', payload=payload, token=session['token']))
        self.assertEqual(result['count'], 2)
        self.assertEqual([row['predicted'] for row in result['rows']], [70., 85.])
        self.assertEqual([row['RI'] for row in result['rows']], [0.6, 0.9])
        if variant == 'HTL':
            self.assertEqual([row['source_pred'] for row in result['rows']], [50., 60.])
        for row in result['rows']:
            self.assertEqual((row['group'], row['model'], row['target'], row['output_unit']),
                             ('Group2', variant + '-RF', 'Vu_kN', 'kN'))
            if variant == 'HTL':
                self.assertEqual((row['source_family'], row['source_mode']), ('ET', 'auto'))
        exported = csv.DictReader(result['csv'].splitlines())
        self.assertEqual([float(row['predicted']) for row in exported], [70., 85.])

    def test_group2_shear_capacity(self):
        self.check_group2('TO')

    def test_group2_shear_capacity_with_automatic_source(self):
        self.check_group2('HTL')


if __name__ == '__main__':
    unittest.main()
