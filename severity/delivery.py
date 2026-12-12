"""Frozen Source1 replay for the course platform."""
import argparse
from functools import lru_cache
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re

import joblib
import numpy as np
import pandas as pd

from severity import ROOT
from severity_binary import calibrated
from severity_runtime import LIMITS, WEATHER, validate_record as validate_si_record
from severity_stage234 import FACILITIES, frame_base
from prepare_model import weather_lag

ARTIFACT = ROOT / 'Analysis/severity_simplification/model.joblib'
DELIVERY = ROOT / 'Analysis/severity_delivery'
MODEL_HASH = 'b926fff2a6650ce775963b54da39a194a7f8245493bab37490f50cb417ad8d1e'
MODEL_NAME = 'Source1 logistic_w1 B28'
VERSION = 'source1-logistic-w1-b926fff2-replay-v1'
THRESHOLD = 0.04489230572669252
MAX_BATCH = 100
MAX_BODY = 256 * 1024
SCOPE = {
    'mode': 'historical_replay', 'dataset': 'US-Accidents March 2023',
    'source': 'Source1', 'retrospective_label_subset': [2, 4],
    'evaluation_start_inclusive': '2021-12-01', 'evaluation_end_exclusive': '2023-04-01',
    'eligibility': 'Only records installed in the server replay catalog',
}
RECORD_FIELDS = ('start_time', 'weather_timestamp', 'timezone', 'start_lat', 'start_lng',
                 'state', 'county', 'city', 'zipcode', 'sunrise_sunset', *WEATHER)
REQUEST_FIELDS = {'mode', 'source', 'replay_id', 'record'}
LIMITATIONS = [
    'Only the archived Source1 grade-2/4 cohort was evaluated.',
    'The score does not estimate grade-4 probability across all accidents.',
    'The threshold flag illustrates research prioritization and has no dispatch authority.',
]
TIMESTAMP = re.compile(r'\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d{1,6})?)?(?:Z|[+-]\d{2}:\d{2})?')


class RequestIssue(ValueError):
    def __init__(self, code, message, status='invalid'):
        super().__init__(message)
        self.code = code
        self.status = status


def normalize_record(value):
    if not isinstance(value, dict):
        raise RequestIssue('invalid_record', 'record must be a JSON object')
    extra = sorted(set(value) - set(RECORD_FIELDS), key=str)
    if extra:
        raise RequestIssue('unknown_fields', f'Unknown record fields: {extra}')
    missing = [field for field in RECORD_FIELDS if field not in WEATHER and field not in value]
    if missing:
        raise RequestIssue('missing_fields', f'Missing record fields: {missing}')
    record = {field: value.get(field) for field in RECORD_FIELDS}
    for field in ('start_time', 'weather_timestamp'):
        if not isinstance(record[field], str) or not TIMESTAMP.fullmatch(record[field]):
            raise RequestIssue('invalid_timestamp', f'{field} must be an ISO date and time')
    if any(isinstance(field, str) and len(field) > 200 for field in record.values()):
        raise RequestIssue('invalid_record', 'Text fields may contain at most 200 characters')
    for field in LIMITS.keys() | {'start_lat', 'start_lng'}:
        if type(record[field]) is int and abs(record[field]) > 10**8:
            raise RequestIssue('invalid_record', f'{field} out of range')
    try:
        normalized = validate_si_record(record, facilities=[])
    except (ValueError, OverflowError) as error:
        message = str(error)
        if message.startswith(('Weather observation must', 'At most one missing')):
            raise RequestIssue('weather_out_of_scope', message, 'unsupported') from error
        raise RequestIssue('invalid_record', message) from error
    if not weather_lag(pd.DataFrame([normalized])).between(0, 30).iloc[0]:
        raise RequestIssue('weather_out_of_scope', 'Local clock lag must be within 0–30 minutes', 'unsupported')
    return normalized


def prepare_features(bundle, records):
    """Select only the canonical input fields before invoking the frozen encoder."""
    frame = pd.DataFrame(records, columns=(*RECORD_FIELDS, 'airport_code'))
    weather = bundle['weather'].transform(frame)
    prepared = weather.assign(**dict.fromkeys(FACILITIES, 0))
    encoder = bundle['encoder']
    features = pd.DataFrame(encoder.encode(prepared), columns=encoder.columns)
    return prepared, features


def response(status, code, message, **details):
    return {
        'status': status, 'code': code, 'supported': status == 'ok',
        'model_name': MODEL_NAME, 'model_version': VERSION, 'model_scope': SCOPE.copy(),
        'research_only': True, 'production_accepted': False,
        'score': None, 'score_type': None, 'decision_threshold': THRESHOLD, 'decision': None,
        'warnings': [], 'limitations': LIMITATIONS.copy(), 'message': message, **details,
    }


class ReplayModel:
    def __init__(self, artifact=ARTIFACT, catalog=DELIVERY / 'replay_catalog.json'):
        # Check the frozen byte identity before opening this trusted local pickle.
        artifact = Path(artifact)
        if sha256(artifact.read_bytes()).hexdigest() != MODEL_HASH:
            raise ValueError('Frozen model hash mismatch')
        self.bundle = joblib.load(artifact)
        encoder = self.bundle['encoder']
        if (self.bundle['threshold'] != THRESHOLD or self.bundle['probability_version'] != 'sigmoid'
                or list(self.bundle['model'].classes_) != [0, 1]
                or list(self.bundle['calibrator'].classes_) != [False, True]
                or len(encoder.columns) != 28):
            raise ValueError('Frozen model components are inconsistent')
        payload = read_json(Path(catalog).read_text(encoding='utf-8'))
        if payload['model_sha256'] != MODEL_HASH or not payload['cases']:
            raise ValueError('Replay catalog does not match the frozen model')
        self.catalog = {}
        for replay_id, record in payload['cases'].items():
            prepared = normalize_record(record)
            if not SCOPE['evaluation_start_inclusive'] <= prepared['start_time'][:10] < SCOPE['evaluation_end_exclusive']:
                raise ValueError(f'Replay case {replay_id} is outside the historical evaluation window')
            self.catalog[replay_id] = prepared

    def info(self):
        return {
            'model_name': MODEL_NAME, 'model_version': VERSION, 'artifact_sha256': MODEL_HASH,
            'model_scope': SCOPE.copy(), 'decision_threshold': THRESHOLD, 'encoding_columns': 28,
            'calibration': 'frozen historical sigmoid', 'probability_validated_for_platform': False,
            'research_only': True, 'production_accepted': False, 'max_batch': MAX_BATCH,
            'replay_ids': list(self.catalog),
        }

    def resolve(self, request):
        if not isinstance(request, dict):
            raise RequestIssue('invalid_request', 'Each request must be a JSON object')
        extra = sorted(set(request) - REQUEST_FIELDS, key=str)
        if extra:
            raise RequestIssue('unknown_fields', f'Unknown request fields: {extra}')
        mode = request.get('mode')
        if mode not in ('historical_replay', 'manual'):
            raise RequestIssue('invalid_mode', 'mode must be historical_replay or manual')
        source = request.get('source')
        if source is not None and (not isinstance(source, str) or not 1 <= len(source.strip()) <= 64):
            raise RequestIssue('invalid_source', 'source must be nonempty text or null')
        replay_id = request.get('replay_id')
        if 'replay_id' in request and (not isinstance(replay_id, str) or not 1 <= len(replay_id) <= 64):
            raise RequestIssue('invalid_replay_id', 'replay_id must be a nonempty string of up to 64 characters')
        if mode == 'historical_replay' and replay_id is None:
            raise RequestIssue('missing_replay_id', 'historical_replay requires replay_id')
        supplied = normalize_record(request['record']) if 'record' in request else None
        if mode == 'manual':
            raise RequestIssue('manual_out_of_scope', 'Use historical accident statistics for manually entered scenarios.', 'unsupported')
        if 'source' in request and source != 'Source1':
            raise RequestIssue('source_out_of_scope', 'An explicitly supplied source must match the historical catalog.', 'unsupported')
        if replay_id not in self.catalog:
            raise RequestIssue('replay_not_found', 'This ID is outside the installed replay catalog.', 'unsupported')
        stored = self.catalog[replay_id]
        if supplied is not None and supplied != stored:
            raise RequestIssue('replay_record_mismatch', 'An echoed record must match the stored historical inputs.', 'unsupported')
        return replay_id, stored

    def predict_batch(self, requests):
        if not isinstance(requests, list) or not 1 <= len(requests) <= MAX_BATCH:
            raise RequestIssue('invalid_batch', f'Provide a list of 1–{MAX_BATCH} requests')
        results = []
        supported = []
        for request in requests:
            try:
                replay_id, stored = self.resolve(request)
            except RequestIssue as error:
                results.append(response(error.status, error.code, str(error)))
            else:
                supported.append((len(results), replay_id, stored))
                results.append(None)
        if supported:
            weather, features = prepare_features(self.bundle, [item[2] for item in supported])
            encoder = self.bundle['encoder']
            raw_scores = self.bundle['model'].predict_proba(features)[:, 1]
            scores = calibrated(self.bundle['calibrator'], raw_scores)
            if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
                raise RuntimeError('Frozen model returned invalid scores')
            categories = frame_base(weather)
            for offset, ((index, replay_id, _), score) in enumerate(zip(supported, scores, strict=True)):
                filled = [key for key in WEATHER if weather.iloc[offset][key + '_was_missing']]
                pooled = [key for key, levels in self.bundle['encoder'].levels.items()
                          if categories.iloc[offset][key] not in levels]
                warnings = [{'code': 'weather_filled', 'fields': filled}] if filled else []
                if pooled:
                    warnings.append({'code': 'category_pooled', 'fields': pooled})
                results[index] = response('ok', 'scored', 'Conditional historical replay score for research prioritization.',
                    replay_id=replay_id, score=float(score), score_type='sigmoid_conditional_grade4_score',
                    decision='prioritize_for_review' if score >= THRESHOLD else 'below_research_threshold',
                    warnings=warnings)
        return results

    def predict(self, request):
        return self.predict_batch([request])[0]


@lru_cache(maxsize=1)
def default_model():
    return ReplayModel()


def predict(request):
    return default_model().predict(request)


def predict_batch(requests):
    return default_model().predict_batch(requests)


def read_json(value):
    def reject_constant(constant):
        raise ValueError(f'Non-JSON number: {constant}')

    def reject_duplicates(pairs):
        result = {}
        for name, item in pairs:
            if name in result:
                raise ValueError(f'Duplicate JSON field: {name}')
            result[name] = item
        return result

    return json.loads(value, parse_constant=reject_constant, object_pairs_hook=reject_duplicates)


def create_server(port=8766, model=None):
    runtime = default_model() if model is None else model

    class Handler(BaseHTTPRequestHandler):
        def send_json(self, status, value):
            body = json.dumps(value, ensure_ascii=False, allow_nan=False).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == '/health':
                self.send_json(200, {'status': 'ok', 'model_version': VERSION})
            elif self.path == '/model-info':
                self.send_json(200, runtime.info())
            else:
                self.send_json(404, response('invalid', 'route_not_found', 'Unknown API route'))

        def do_POST(self):
            if self.path not in ('/predict/severity', '/predict/severity/batch'):
                self.send_json(404, response('invalid', 'route_not_found', 'Unknown API route'))
                return
            if self.headers.get_content_type() != 'application/json':
                self.send_json(415, response('invalid', 'invalid_content_type', 'Send application/json'))
                return
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if length < 1:
                    raise ValueError('Missing JSON body')
            except ValueError as error:
                self.send_json(400, response('invalid', 'invalid_json', str(error)))
                return
            if length > MAX_BODY:
                self.send_json(413, response('invalid', 'body_too_large', 'JSON exceeds 256 KiB'))
                return
            try:
                payload = read_json(self.rfile.read(length).decode('utf-8'))
            except (ValueError, RecursionError) as error:
                self.send_json(400, response('invalid', 'invalid_json', str(error)))
                return
            if self.path.endswith('/batch'):
                try:
                    if not isinstance(payload, dict) or set(payload) != {'records'}:
                        raise RequestIssue('invalid_batch', 'Send an object containing only records')
                    results = runtime.predict_batch(payload['records'])
                except RequestIssue as error:
                    self.send_json(422, response(error.status, error.code, str(error)))
                    return
                self.send_json(200, {'model_version': VERSION, 'results': results})
            else:
                result = runtime.predict(payload)
                self.send_json(422 if result['status'] == 'invalid' else 200, result)

    return ThreadingHTTPServer(('127.0.0.1', port), Handler)


def configure_parser(parser):
    commands = parser.add_subparsers(dest='delivery_command', required=True)
    serve = commands.add_parser('serve')
    serve.add_argument('--port', type=int, default=8766)
    score = commands.add_parser('predict')
    score.add_argument('input', type=Path)
    score.add_argument('--batch', action='store_true')


def run_command(args):
    if args.delivery_command == 'serve':
        with create_server(args.port) as server:
            print(f'Severity replay listening on http://127.0.0.1:{server.server_port}', flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
    else:
        request = read_json(args.input.read_text(encoding='utf-8-sig'))
        if args.batch:
            result = {'model_version': VERSION, 'results': predict_batch(request['records'])}
        else:
            result = predict(request)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
