"""Check a running Drama 3 server using generated audio and standard task APIs.

Uses the Python standard library. Start the server described in the model guide,
then pass --base-url and an output directory. No reference dataset is needed.
"""

import argparse
import base64
import io
import json
import math
import struct
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path


parser = argparse.ArgumentParser()
parser.add_argument('--output-directory', type=Path, required=True)
parser.add_argument('--duration-limit-sec', type=int, default=12000, help='Expected offline session limit')
parser.add_argument('--base-url', default='http://127.0.0.1:8035')
parser.add_argument('--timeout', type=float, default=600, help='Per-request timeout, including a cold model load')
parser.add_argument('--offline-model', help='Offline Drama 3 model ID for exact duration checks')
parser.add_argument('--lora-ids', nargs=2, metavar=('A', 'B'),
                    help='Check two distinct Drama 3 tower adapters installed under fish_drama3.lora_root')
arguments = parser.parse_args()
arguments.output_directory.mkdir(parents=True, exist_ok=True)
report = {'base_url': arguments.base_url, 'family': 'fish_drama3', 'checks': {}}


def request(path, body=None):
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode('utf-8')
    return urllib.request.urlopen(urllib.request.Request(
        arguments.base_url + path, data=data,
        headers={'Content-Type': 'application/json'}), timeout=arguments.timeout)


def json_request(path, body=None):
    with request(path, body) as response:
        assert response.status == 200
        return json.load(response)


def wav_info(payload):
    with wave.open(io.BytesIO(payload), 'rb') as audio:
        rate = audio.getframerate()
        channels = audio.getnchannels()
        width = audio.getsampwidth()
        count = audio.getnframes()
        pcm = audio.readframes(count)
    assert rate == 44100 and channels == 1 and width == 2 and count > 0
    samples = struct.unpack('<' + 'h' * (len(pcm) // 2), pcm)
    rms = math.sqrt(sum((sample / 32768) ** 2 for sample in samples) / len(samples))
    assert rms > 0.0001
    return {'sample_rate': rate, 'channels': channels, 'seconds': count / rate, 'rms': rms}, pcm


def stream(path, body, audio_type, done_type):
    started = time.perf_counter()
    first_audio = None
    events = []
    complete = False
    with request(path, body) as response:
        assert response.status == 200
        assert 'text/event-stream' in response.headers.get('Content-Type', '')
        for line in response:
            text = line.decode('utf-8').strip()
            if not text.startswith('data: '):
                continue
            data = text[6:]
            if data == '[DONE]':
                complete = True
                break
            event = json.loads(data)
            assert event.get('type') != 'error', event
            if event.get('type') == audio_type and first_audio is None:
                if audio_type == 'speech.audio.delta' or event.get('event', {}).get('audio'):
                    first_audio = time.perf_counter() - started
            events.append(event)
    assert complete and first_audio is not None
    assert any(event.get('type') == done_type for event in events)
    return events, {'first_audio_ms': first_audio * 1000,
                    'wall_seconds': time.perf_counter() - started,
                    'event_count': len(events), 'completed': complete}


try:
    report['checks']['health'] = json_request('/health')
    report['checks']['models_before'] = json_request('/v1/models?include_session_options=true')

    speech = {'model': 'drama-3', 'input': 'Drama Three is running through the native audio cpp server.',
              'max_tokens': 150, 'seed': 123, 'response_format': 'wav'}
    original_speech = dict(speech)
    started = time.perf_counter()
    with request('/v1/audio/speech', speech) as response:
        assert response.status == 200 and 'audio/wav' in response.headers.get('Content-Type', '')
        payload = response.read()
    info, first_pcm = wav_info(payload)
    info['wall_seconds_including_lazy_load'] = time.perf_counter() - started
    (arguments.output_directory / 'drama3-http.wav').write_bytes(payload)
    report['checks']['wav_response'] = info

    if arguments.offline_model:
        limit = arguments.duration_limit_sec
        # Exercise the exact boundary with a small configured limit, avoiding a multi-GiB default response.
        target = min(limit, 12)
        offline = {**speech, 'model': arguments.offline_model}
        with request('/v1/audio/speech', offline) as response:
            _, original = wav_info(response.read())
        with request('/v1/audio/speech', {**offline, 'options': {'duration_sec': target}}) as response:
            with wave.open(io.BytesIO(response.read()), 'rb') as audio:
                assert audio.getnframes() == target * audio.getframerate()
                assert audio.readframes(len(original) // audio.getsampwidth()) == original
                assert not audio.readframes(audio.getnframes()).strip(b'\x00')
        try:
            request('/v1/audio/speech', {**offline, 'options': {'duration_sec': limit + 0.01}})
        except urllib.error.HTTPError as error:
            detail = json.load(error)['error']
            assert error.code == 400 and detail['type'] == 'invalid_request_error', detail
            assert 'duration_sec' in detail['message'] and str(limit) in detail['message'], detail
        else:
            raise AssertionError('Excessive duration accepted')
        report['checks']['offline_duration_limit'] = limit

    speech['response_format'] = 'pcm'
    speech['stream_format'] = 'sse'
    events, timing = stream('/v1/audio/speech', speech, 'speech.audio.delta', 'speech.audio.done')
    pcm = b''.join(base64.b64decode(event['audio']) for event in events
                   if event.get('type') == 'speech.audio.delta')
    assert pcm == first_pcm, 'WAV and SSE PCM disagree for identical seeded requests.'
    timing['matches_wav_samples'] = True
    timing['audio_bytes'] = len(pcm)
    report['checks']['streaming_speech'] = timing

    take_body = {'model': 'drama-3', 'stream_format': 'sse',
                 'request': {'text': 'The report is due on Wednesday.', 'max_tokens': 150, 'seed': 123}}
    events, timing = stream('/v1/tasks/stream', take_body, 'task.stream.event', 'task.stream.done')
    result = next(event['result'] for event in events if event.get('type') == 'task.stream.done')
    artifacts = result['artifacts']
    artifact = next(item for item in artifacts if item['id'] == 'drama3_take')
    assert artifact['kind'] == 'acoustic_tokens' and artifact['meta']['family'] == 'fish_drama3'
    take = json.loads(base64.b64decode(artifact['payload']))
    assert len(take['vq_codes']) == 10 and len(take['vq_codes'][0]) > 0
    (arguments.output_directory / 'drama3-server-previous-take.json').write_text(
        json.dumps(take), encoding='utf-8')
    timing['artifact_id'] = artifact['id']
    timing['codebook_count'] = len(take['vq_codes'])
    timing['acoustic_frames'] = len(take['vq_codes'][0])
    report['checks']['streaming_take_artifact'] = timing

    edit_body = {'model': 'drama-3',
                 'request': {'text': 'The report is due on Thursday.',
                             'max_tokens': 150, 'seed': 123, 'artifacts': artifacts}}
    started = time.perf_counter()
    edit = json_request('/v1/tasks/run', edit_body)
    edit_audio = base64.b64decode(edit['audio'])
    info, _ = wav_info(edit_audio)
    info['wall_seconds'] = time.perf_counter() - started
    assert any(item['id'] == 'drama3_take' for item in edit['artifacts'])
    (arguments.output_directory / 'drama3-http-edit.wav').write_bytes(edit_audio)
    report['checks']['continuation_artifact_input'] = info

    # Reuse our own generated sample as the voice reference, with its known text.
    reference_path = (arguments.output_directory / 'drama3-http.wav').resolve()
    reference_request = {'text': 'Prepare the reference.', 'voice_ref': str(reference_path),
                         'options': {'reference_text': speech['input'], 'encode_reference_only': True}}
    encoded = json_request('/v1/tasks/run', {'model': 'drama-3', 'request': reference_request})
    assert not encoded.get('audio')
    reference_artifact = next(item for item in encoded['artifacts'] if item['id'] == 'drama3_reference_0')
    reference = json.loads(base64.b64decode(reference_artifact['payload']))
    assert len(reference['vq_codes']) == 10 and len(reference['vq_codes'][0]) > 0
    report['checks']['reference_encoding'] = {'codebooks': 10, 'frames': len(reference['vq_codes'][0])}

    cloned_request = {'text': 'This voice reference came from the model itself.', 'voice_ref': str(reference_path),
                      'seed': 123, 'max_tokens': 200, 'options': {'reference_text': speech['input']}}
    cloned = json_request('/v1/tasks/run', {'model': 'drama-3', 'request': cloned_request})
    cloned_audio = base64.b64decode(cloned['audio'])
    info, default_pcm = wav_info(cloned_audio)
    assert not cloned['custom_schema_output']['data']['reached_limit']
    (arguments.output_directory / 'drama3-http-clone.wav').write_bytes(cloned_audio)
    preencoded_request = {'text': cloned_request['text'], 'seed': 123, 'max_tokens': 200,
                          'options': {'references': json.dumps([{'text': speech['input'], 'vq_codes': reference['vq_codes']}])}}
    preencoded = json_request('/v1/tasks/run', {'model': 'drama-3', 'request': preencoded_request})
    assert cloned_audio == base64.b64decode(preencoded['audio']), 'Inline reference and prepared-code cloning disagree.'
    info['prepared_reference_matches_inline_audio'] = True
    report['checks']['voice_cloning'] = info

    long_text = (
        'The garden was quiet after the rain. Small drops shone on the leaves beside the window. '
        'A warm breeze moved through the open door. I put the book on the table and listened to the birds outside. '
        'There was nothing else I needed to do. For a moment, I stayed still and enjoyed the peaceful morning.')
    long_form = json_request('/v1/tasks/run', {'model': 'drama-3', 'request': {
        'text': long_text, 'seed': 123, 'max_tokens': 150, 'options': {'text_chunk_size': 80}}})
    long_audio = base64.b64decode(long_form['audio'])
    info, _ = wav_info(long_audio)
    generation = long_form['custom_schema_output']['data']
    assert not generation['reached_limit'], 'A long-form chunk reached its frame limit.'
    assert generation['frames'] > 150, 'Long-form request did not exceed the per-chunk budget.'
    (arguments.output_directory / 'drama3-http-long-form.wav').write_bytes(long_audio)
    info['frames'] = generation['frames']
    info['per_chunk_max_tokens'] = 150
    report['checks']['long_form_chunking'] = info

    if arguments.lora_ids:
        # Keep the text, reference, sampler and seed fixed. Only the adapter changes.
        def clone_pcm(adapter_id=None):
            options = cloned_request['options'].copy()
            if adapter_id is not None:
                options['lora_id'] = adapter_id
            body = dict(cloned_request, options=options)
            result = json_request('/v1/tasks/run', {'model': 'drama-3', 'request': body})
            return wav_info(base64.b64decode(result['audio']))[1]

        a, b = arguments.lora_ids
        # An empty ID overrides default_request_options.lora_id for this request.
        base_pcm = clone_pcm('')
        first_a = clone_pcm(a)
        first_b = clone_pcm(b)
        assert len({first_a, first_b, base_pcm}) == 3, 'Use two distinct, nonzero adapters.'
        assert clone_pcm(a) == first_a, 'Switching back to A changed seeded PCM.'
        assert clone_pcm('') == base_pcm, 'Clearing the adapter failed to restore base audio.'
        # Leave a non-default adapter active so omission must actually switch back.
        other_pcm = clone_pcm(b if first_a == default_pcm else a)
        assert other_pcm != default_pcm, 'Expected a non-default adapter before testing omission.'
        assert clone_pcm() == default_pcm, 'Omitting the adapter failed to restore default audio.'
        report['checks']['tower_lora'] = {
            'distinct': True, 'restored_a': True, 'restored_base': True, 'restored_default': True}

    # A positive request budget larger than the maximum context is capped after prefill.
    oversized = json_request('/v1/tasks/run', {'model': 'drama-3', 'request': {
        'text': 'Hello.', 'max_tokens': 262145, 'seed': 123}})
    info, _ = wav_info(base64.b64decode(oversized['audio']))
    frames = oversized['custom_schema_output']['data']['frames']
    assert 0 < frames < 262145, 'Speech exceeded the available context.'
    report['checks']['oversized_frame_budget'] = dict(info, frames=frames)

    malformed_history = (arguments.output_directory / 'malformed-history.json').resolve()
    malformed_history.write_text('[', encoding='utf-8')
    malformed_artifact = {'id': 'drama3_take', 'kind': 'acoustic_tokens',
                          'payload': base64.b64encode(b'[').decode('ascii'),
                          'meta': {'family': 'fish_drama3', 'schema': 'drama3_take_v1'}}
    rejected = []
    invalid_requests = [
        {'text': 'Hello.', 'options': {'lora_id': '../adapter'}},
        {'text': '<|speaker:16|> Hello.', 'max_tokens': 50},
        {'text': '<|im_start|> Hello.', 'max_tokens': 50},
        {'text': 'Hello.', 'max_tokens': 0},
        {'text': 'Hello.', 'voice_ref': str(reference_path), 'max_tokens': 50},
        {'text': 'Hello.', 'max_tokens': 50,
         'options': {'references': json.dumps([{'text': 'Hello.', 'vq_codes': [[0]] * 9}])}},
        {'text': 'Hello.', 'max_tokens': 50,
         'options': {'references': json.dumps([{'text': 'Hello.', 'vq_codes': [[1.5]] + [[0]] * 9}])}},
        {'text': 'Hello.', 'max_tokens': 50,
         'options': {'references': json.dumps([{'text': 'Hello.', 'vq_codes': 'invalid'}])}},
        {'text': 'Hello.', 'max_tokens': 50, 'options': {'references': '['}},
        {'text': 'Hello.', 'max_tokens': 50, 'options': {'references': '{}'}},
        {'text': 'Hello.', 'max_tokens': 50, 'options': {'references': '[null]'}},
        {'text': 'Hello.', 'max_tokens': 50,
         'options': {'references': json.dumps([{'vq_codes': [[0]] * 10}])}},
        {'text': 'Hello.', 'max_tokens': 50,
         'options': {'references': json.dumps([{'text': 123, 'vq_codes': [[0]] * 10}])}},
        {'text': 'Hello.', 'max_tokens': 50,
         'options': {'references': json.dumps([{'text': 'Hello.', 'audio_path': 123}])}},
        {'text': 'Hello.', 'max_tokens': 50,
         'options': {'references': json.dumps([{'text': 'Hello.', 'audio': 123}])}},
        {'text': 'Hello.', 'max_tokens': 50, 'options': {'multi_reference_cond': '['}},
        {'text': 'Hello.', 'max_tokens': 50, 'options': {'previous_takes': '['}},
        {'text': 'Hello.', 'max_tokens': 50,
         'options': {'previous_takes': json.dumps([{'vq_codes': [[0]] * 10}])}},
        {'text': 'Hello.', 'max_tokens': 50, 'options': {'previous_takes_file': str(malformed_history)}},
        {'text': 'Hello.', 'max_tokens': 50, 'artifacts': [malformed_artifact]},
    ]
    for invalid in invalid_requests:
        try:
            json_request('/v1/tasks/run', {'model': 'drama-3', 'request': invalid})
        except urllib.error.HTTPError as error:
            detail = json.loads(error.read())
            assert error.code == 400 and detail['error']['type'] == 'invalid_request_error', detail
            rejected.append({'status': error.code, 'message': detail['error']['message']})
        else:
            raise AssertionError('Invalid Drama 3 request was accepted.')
    report['checks']['invalid_requests'] = rejected

    with request('/v1/audio/speech', original_speech) as response:
        assert response.read() == payload, 'A repeated seeded request changed after cloning and continuation.'
    report['checks']['repeated_request_after_mixed_tasks'] = {'wav_exact': True}
    report['checks']['models_after'] = json_request('/v1/models?include_session_options=true')
    report['passed'] = True
finally:
    (arguments.output_directory / 'drama3-server-check.json').write_text(
        json.dumps(report, indent=2), encoding='utf-8')

print(json.dumps(report, indent=2))
