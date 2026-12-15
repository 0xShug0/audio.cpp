#!/usr/bin/env python3
"""Validate the server contract and, with --server, its actual HTTP surface.

python tests/server/test_openapi.py --server build/debug/bin/audiocpp_server
Development dependencies: tools/docs/requirements.txt. No model weights.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import re
import unittest
import urllib.request

from jsonschema import Draft202012Validator, ValidationError
from openapi_spec_validator import validate as validate_openapi
from referencing import Registry, Resource

from server_test_utils import Server

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("generate_server_api", ROOT / "tools/docs/generate_server_api.py")
generator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(generator)
DOCUMENT = generator.load_contract()
BASE = "urn:audiocpp:openapi"
RESOURCE = Resource.from_contents({"$schema": Draft202012Validator.META_SCHEMA["$id"], **DOCUMENT})
REGISTRY = Registry().with_resource(BASE, RESOURCE)
SERVER = None
OUTPUT = ROOT / "build/logs/server-api-contract/http"


def validate_schema(name, value):
    Draft202012Validator({"$ref": BASE + "#/components/schemas/" + name}, registry=REGISTRY).validate(value)


class ContractTests(unittest.TestCase):
    def test_standard_and_generated_outputs(self):
        validate_openapi(DOCUMENT)
        generator.generate(check=True)

    def test_every_registered_core_route_is_described(self):
        routes = set()
        for name in ['request_dispatch.h', 'runtime.cpp']:
            text = (ROOT / 'app/server' / name).read_text()
            routes.update((method.lower(), path) for method, path in re.findall(
                r'(?:request|extra)\.method == "(GET|POST)"\s*&&\s*(?:request|extra)\.path == "([^"]+)"', text))
        # The dispatcher groups these two path aliases in one conditional.
        routes.update([('get', '/'), ('get', '/index.html'), ('get', '/sw.js'), ('get', '/service-worker.js')])
        described = {(method, path) for path, item in DOCUMENT['paths'].items()
                     for method in item if method in {'get', 'post'}}
        self.assertEqual(routes, described)

    def test_generic_input_fields_are_not_lost(self):
        source = (ROOT / 'app/cli/request.cpp').read_text().split('TaskRequest build_request_from_json(', 1)[1].split('\n}\n', 1)[0]
        fields = set(re.findall(r'json_optional_(?:string|float)\(value, "([^"]+)"', source))
        fields.update(re.findall(r'value\.find\("([^"]+)"\)', source))
        fields.update(re.findall(r'set_option_from_json_field\(request\.options, value, "([^"]+)"', source))
        described = set(DOCUMENT['components']['schemas']['TaskRequest']['properties'])
        self.assertEqual(fields, described)

    def test_speech_and_transcription_inputs_match_handlers(self):
        source = (ROOT / 'app/server/server_protocol.cpp').read_text()
        speech = source.split('read_speech_request(const Value &body,', 1)[1].split('\n}\n', 1)[0]
        fields = set(re.findall(r'body\.find\("([^"]+)"', speech))
        fields.update(re.findall(r'(?:require_string|optional_string)\(body,\s*"([^"]+)"', speech))
        fields.update(re.findall(r'add_option_from_json\(request.options,\s*body,\s*"([^"]+)"', speech))
        declared = set(DOCUMENT['components']['schemas']['SpeechRequest']['properties'])
        self.assertFalse(fields - declared, fields - declared)
        runtime = (ROOT / 'app/server/runtime.cpp').read_text()
        multipart = runtime.split('HttpResponse ServerState::handle_transcription_multipart(', 1)[1].split('\n}\n', 1)[0]
        fields = set(re.findall(r'part.name == "([^"]+)"', multipart))
        schemas = DOCUMENT['components']['schemas']
        detail_fields, _ = generator.properties(DOCUMENT, schemas['TranscriptionDetailsMultipart'])
        self.assertEqual(fields, set(detail_fields))
        self.assertEqual(fields - {'options', 'chunking_strategy'}, set(schemas['TranscriptionMultipart']['properties']))
        for name in ['options', 'chunking_strategy']:
            self.assertIn(f'detail && part.name == "{name}"', multipart)

    def test_live_query_fields_match_handlers(self):
        source = (ROOT / 'app/server/runtime.cpp').read_text()
        for function, path in [('handle_speech_live', '/v1/audio/speech/live'),
                               ('handle_transcription_live', '/v1/audio/transcriptions/live')]:
            body = source.split('HttpResponse ServerState::' + function + '(', 1)[1].split('\n}\n', 1)[0]
            fields = set(re.findall(r'(?:decoded_)?query_param\(request.query, "([^"]+)"', body))
            fields.update(re.findall(r'parse_bounded_int\("([^"]+)"', body))
            fields.update(re.findall(r'add_query_option\("([^"]+)"', body))
            described = {p['name'] for p in DOCUMENT['paths'][path]['post']['parameters']}
            if function == 'handle_transcription_live':
                details = {p['name'] for p in DOCUMENT['paths'][path + '/details']['post']['parameters']}
                self.assertEqual(fields, details)
                self.assertEqual(details - described, {'options', 'chunking_strategy'})
            else:
                self.assertEqual(fields, described)

    def test_serialized_outputs_are_described(self):
        source = (ROOT / 'app/server/server_protocol.cpp').read_text()
        for function, schema in [('task_result_json_with_timing', 'TaskResult'), ('stream_event_json', 'StreamEvent')]:
            body = source.split(function + '(', 1)[1].split('\n}\n', 1)[0]
            fields = set(re.findall(r'field\("([^"]+)"', body))
            self.assertFalse(fields - set(DOCUMENT['components']['schemas'][schema]['properties']))

    def test_important_transport_differences(self):
        schemas = DOCUMENT['components']['schemas']
        self.assertNotIn('audio_base64', schemas['TaskRequest']['properties'])
        self.assertIn('audio_base64', schemas['RunTaskRequest']['allOf'][1]['properties'])
        self.assertNotIn('options', schemas['TranscriptionMultipart']['properties'])
        self.assertNotIn('chunking_strategy', schemas['TranscriptionMultipart']['properties'])
        self.assertIn('options', schemas['TranscriptionRequest']['properties'])
        self.assertNotIn('timing', schemas['BatchTranscriptionResult']['properties'])
        self.assertIn('partial_text_snapshot', schemas['StreamEvent']['properties'])

    def test_details_stream_requests(self):
        strategy = {'type': 'server_vad', 'silence_duration_ms': 500,
                    'threshold': 0.5, 'prefix_padding_ms': 300}
        validate_schema('ChunkingStrategy', strategy)
        validate_schema('TranscriptionDetailsRequest', {
            'model': 'example', 'audio': 'input.wav', 'stream': True,
            'options': {'return_timestamps': True}, 'chunking_strategy': strategy})
        validate_schema('TranscriptionDetailsMultipart', {
            'model': 'example', 'file': 'WAV bytes', 'stream': 'true',
            'options': '{"return_timestamps":true}', 'chunking_strategy': json.dumps(strategy)})
        # Existing non-streaming details ignores this field, including invalid values.
        validate_schema('TranscriptionDetailsRequest', {
            'model': 'example', 'audio': 'input.wav', 'chunking_strategy': {'ignored': True}})
        with self.assertRaises(ValidationError):
            validate_schema('TranscriptionDetailsRequest', {
                'model': 'example', 'audio': 'input.wav', 'stream': True,
                'chunking_strategy': {'type': 'server_vad', 'silence_duration_ms': 0.5}})
        for bad in ['auto', {}, {'type': 'semantic_vad', 'silence_duration_ms': 500},
                    {'type': 'server_vad', 'silence_duration_ms': -0.5},
                    {'type': 'server_vad', 'silence_duration_ms': 0.5},
                    {'type': 'server_vad', 'silence_duration_ms': '500'},
                    {'type': 'server_vad', 'silence_duration_ms': 2147483648},
                    {**strategy, 'threshold': 0.7}, {**strategy, 'prefix_padding_ms': 0.5},
                    {**strategy, 'unknown': True}]:
            with self.subTest(strategy=bad), self.assertRaises(ValidationError):
                validate_schema('ChunkingStrategy', bad)

    def test_details_stream_events(self):
        word = {'word': 'hello', 'start': 0.0, 'end': 0.2,
                'start_sample': 0, 'end_sample': 3200, 'confidence': 0.8}
        validate_schema('TranscriptWordsDelta', {
            'type': 'transcript.words.delta', 'index': 0, 'words': [word], 'sample_rate': 16000})
        validate_schema('TranscriptWordsDelta', {
            'type': 'transcript.words.delta', 'index': 0, 'words': [], 'sample_rate': 16000})
        with self.assertRaises(ValidationError):
            validate_schema('TranscriptWordsDelta', {
                'type': 'transcript.words.delta', 'words': [word], 'sample_rate': 16000})
        validate_schema('TranscriptSegment', {
            'type': 'transcript.text.segment', 'id': 'seg_0', 'start': 0.0, 'end': 0.2,
            'start_sample': 0, 'end_sample': 3200, 'confidence': 0, 'sample_rate': 16000})
        validate_schema('InputAudioSpeechStarted', {
            'type': 'input_audio_buffer.speech_started', 'audio_start_ms': 0,
            'sample': 0, 'sample_rate': 16000})
        validate_schema('InputAudioSpeechStopped', {
            'type': 'input_audio_buffer.speech_stopped', 'audio_end_ms': 200,
            'sample': 3200, 'sample_rate': 16000})
        validate_schema('TranscriptDetailsDone', {
            'type': 'transcript.text.done', 'text': 'hello', 'language': 'en',
            'words': [{k: v for k, v in word.items() if k not in {'start', 'end'}}],
            'sample_rate': 16000, 'timing': {'ttft_ms': 10}})
        for path in ['/v1/audio/transcriptions/details', '/v1/audio/transcriptions/live/details']:
            names = {e['$ref'].rsplit('/', 1)[-1] for e in DOCUMENT['paths'][path]['post']['x-sse-events']}
            self.assertTrue({'TranscriptWordsDelta', 'TranscriptSegment', 'InputAudioSpeechStarted',
                             'InputAudioSpeechStopped', 'TranscriptDetailsDone', 'DiarizationEvent'} <= names)
        for path in ['/v1/audio/transcriptions', '/v1/audio/transcriptions/live']:
            self.assertNotIn({'$ref': '#/components/schemas/TranscriptWordsDelta'},
                             DOCUMENT['paths'][path]['post']['x-sse-events'])

    def test_examples_and_wrapper_forms(self):
        for name, schema in DOCUMENT['components']['schemas'].items():
            for example in schema.get('examples', []):
                with self.subTest(schema=name):
                    validate_schema(name, example)
        for value in [{'model':'example','request':{'text':'Hello'}},
                      {'model':'example','text':'Hello'},
                      {'model':'example','request':{'audio_base64':'UklGRg=='}}]:
            validate_schema('RunRequest', value)
        with self.assertRaises(ValidationError):
            validate_schema('RunRequest', {'model':'example','request':{'audio':'a.wav','audio_base64':'UklGRg=='}})
        validate_schema('ModelLoad', {'id':'example','path':'model.gguf','family':'pocket_tts'})
        validate_schema('ModelLoad', {'id':'example','package_id':'example-q8'})
        with self.assertRaises(ValidationError):
            validate_schema('ModelLoad', {'id':'example','path':'model.gguf'})

    def test_duplicate_json_keys_fail(self):
        with self.assertRaisesRegex(ValueError, 'duplicate JSON key'):
            json.loads('{"paths": {}, "paths": {}}', object_pairs_hook=generator.unique_keys)

    def test_model_discovery(self):
        if SERVER is None:
            self.skipTest('pass --server to run real HTTP checks')
        model = {'id': 'kitten', 'family': 'kitten_tts', 'task': 'tts', 'mode': 'offline',
                 'path': str(OUTPUT / 'unloaded-model'), 'lazy': True,
                 'session_options': {'weight_type': 'f16'},
                 'model_spec_override': str(ROOT / 'model_specs/kitten_tts.json')}
        for parallel in (False, True):
            with self.subTest(parallel=parallel), Server(
                    SERVER, [model], 'cpu', 0, OUTPUT / f'session-params-{parallel}',
                    parallel_jobs=parallel, extra_args=('--log',)) as server:
                def entry(query):
                    status, result = server.api('/v1/models' + query)
                    self.assertEqual(status, 200)
                    row = result['data'][0]
                    validate_schema('Model', row)
                    return row

                base = entry('')
                self.assertFalse(base['loaded'])
                self.assertFalse({'params', 'session_options', 'session_params'} & base.keys())
                self.assertNotIn('spec', base)
                self.assertEqual(entry('?include_spec=false'), base)
                spec = json.loads(Path(model['model_spec_override']).read_text(encoding='utf-8'))
                self.assertEqual(entry('?include_spec=true'), dict(base, spec=spec))
                session = entry('?include_session_params=true')
                declared = session.pop('session_params')
                self.assertEqual(session, base)
                weight = next(item for item in declared if item['name'] == 'weight_type')
                self.assertEqual(weight['default'], 'native')
                self.assertIn('f16', weight['values'])
                combined = entry('?include_session_params=1&include_params=true&include_session_options=1'
                                 '&include_spec=1')
                self.assertEqual(combined['spec'], spec)
                self.assertEqual(combined['session_params'], declared)
                self.assertEqual(combined['session_options']['weight_type'], 'f16')
                self.assertEqual(combined['params'], entry('?include_params=1')['params'])

    def test_http_ordinary(self):
        if SERVER is None:
            self.skipTest('pass --server to run real HTTP checks')
        with Server(
                SERVER, [{'id':'metadata-only', 'family':'kitten_tts', 'task':'tts', 'mode':'offline',
                          'path':str(OUTPUT / 'unloaded-model'), 'lazy':True,
                          'model_spec_override':str(ROOT / 'model_specs/kitten_tts.json')}],
                'cpu', 0, OUTPUT / 'ordinary',
                extra_args=('--log',)) as server:
            with urllib.request.urlopen(server.url + '/openapi.json', timeout=10) as response:
                self.assertEqual(response.status, 200)
                self.assertEqual(response.headers.get_content_type(), 'application/json')
                served = response.read()
            self.assertEqual(served, (ROOT / 'app/server/server_contract.json').read_bytes())
            self.assertEqual(json.loads(served), DOCUMENT)
            (server.out / 'openapi-served.json').write_bytes(served)
            status, health = server.api('/health')
            self.assertEqual(status, 200)
            validate_schema('Health', health)
            status, models = server.api('/v1/models?include_params=true')
            self.assertEqual(status, 200)
            self.assertEqual(len(models['data']), 1)
            validate_schema('Model', models['data'][0])
            self.assertFalse(models['data'][0]['loaded'])
            self.assertIn('params', models['data'][0])
            self.assertNotIn('session_params', models['data'][0])
            status, error = server.api('/not-an-api')
            self.assertEqual(status, 404)
            validate_schema('Error', error)
            status, error = server.api('/v1/models/unload', {'id':'absent'})
            self.assertEqual(status, 403)
            validate_schema('Error', error)
            status, recipes = server.api('/v1/recipes')
            self.assertEqual(status, 200)
            validate_schema('RecipeList', recipes)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--server', type=Path)
    args, rest = parser.parse_known_args()
    SERVER = args.server.resolve() if args.server else None
    unittest.main(argv=[__file__, *rest])
