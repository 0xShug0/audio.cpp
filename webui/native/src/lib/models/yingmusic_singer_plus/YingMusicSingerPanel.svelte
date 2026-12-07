<script lang="ts">
  import { onMount } from 'svelte';
  import { browserDecodeToWav } from '$lib/audio';
  import { base64AudioBlob, runTask, uploadFile, uploadWav } from '$lib/api';
  import MediaPreview from '$lib/MediaPreview.svelte';
  import type { PanelRunContext, PanelRunOutcome, RegisterPanelRunner } from '$lib/models/panel_runner';

  export let busy = false;
  export let setPanelRunner: RegisterPanelRunner = () => () => {};

  let melody: File | null = null;
  let reference: File | null = null;
  let referenceText = '';
  let lyrics = '';
  let alignment: File | null = null;
  let chunkSeconds = 15;

  async function run(context: PanelRunContext): Promise<PanelRunOutcome> {
    if (!melody) throw context.warning('Choose the isolated melody vocals.');
    if (!reference) throw context.warning('Choose a reference voice recording.');
    if (!referenceText.trim()) throw context.warning('Enter the exact reference transcript.');
    if (!lyrics.trim()) throw context.warning('Enter the new lyrics.');
    const melodyFile = melody;
    const referenceFile = reference;
    const alignmentFile = alignment;
    const targetLyrics = lyrics.trim();
    const transcript = referenceText.trim();
    const options: Record<string, unknown> = { ...context.options, seed: context.seed, reference_text: transcript };
    if (alignmentFile && options.lyric_alignment === 'put_to_front') {
      throw context.warning('Timed lyrics require sentence_level lyric placement.');
    }
    await context.ensureLoaded('offline');
    context.setStatus('Uploading melody, reference voice and lyrics…');
    const audio = await uploadWav(await browserDecodeToWav(melodyFile), context.signal);
    const voiceRef = await uploadWav(await browserDecodeToWav(referenceFile), context.signal);
    const artifacts = alignmentFile ? [{ id: 'lyrics', kind: 'transcript_alignment',
      path: await uploadFile(alignmentFile, context.signal) }] : undefined;
    context.setStatus('Generating singing…');
    const result = await runTask({
      model: context.modelId,
      request: { audio, voice_ref: voiceRef, text: targetLyrics,
        options: alignmentFile ? { ...options, audio_chunk_duration_sec: chunkSeconds } : options,
        ...(artifacts ? { artifacts } : {}) }
    }, context.signal);
    if (typeof result.audio !== 'string') throw new Error('YingMusic-Singer-Plus returned no audio.');
    return { audio: base64AudioBlob(result.audio), text: '',
      json: JSON.stringify(result, (key, value) => key === 'audio' && typeof value === 'string'
        ? `<base64 audio: ${value.length} chars>` : value, 2) };
  }

  onMount(() => setPanelRunner(run));
</script>

<div class="singing-inputs">
  <p class="model-notice" role="note"><strong>Inputs:</strong> Use isolated vocals for the melody. The reference recording needs its exact transcript. Without timed lyrics, the reference and melody together must fit about 190 seconds.</p>
  <label for="yingmusic-melody">Melody vocals <span>required</span></label>
  <input id="yingmusic-melody" class="file-native" type="file" accept="audio/*" disabled={busy}
    on:change={(event) => melody = event.currentTarget.files?.[0] || null} />
  <label class="file-picker" for="yingmusic-melody"><strong>Choose melody</strong><span>{melody?.name || 'No recording selected'}</span></label>
  <MediaPreview file={melody} kind="audio" label="Melody preview" />
  <label for="yingmusic-reference">Reference voice <span>required</span></label>
  <input id="yingmusic-reference" class="file-native" type="file" accept="audio/*" disabled={busy}
    on:change={(event) => reference = event.currentTarget.files?.[0] || null} />
  <label class="file-picker" for="yingmusic-reference"><strong>Choose reference</strong><span>{reference?.name || 'No recording selected'}</span></label>
  <MediaPreview file={reference} kind="audio" label="Reference voice preview" />
  <label for="yingmusic-reference-text">Reference transcript <span>required</span></label>
  <textarea id="yingmusic-reference-text" rows="3" bind:value={referenceText} disabled={busy}
    placeholder="Exact words sung or spoken in the reference recording"></textarea>
  <label for="yingmusic-lyrics">New lyrics <span>required</span></label>
  <textarea id="yingmusic-lyrics" rows="4" bind:value={lyrics} disabled={busy}
    placeholder="Enter the lyrics to sing"></textarea>
  <details>
    <summary>Timed lyrics for longer recordings</summary>
    <p>Optional alignment JSON must match the melody recording's sample rate and the new lyrics. Upload a WAV melody to preserve its sample rate.</p>
    <label for="yingmusic-alignment">Lyric alignment JSON</label>
    <input id="yingmusic-alignment" class="file-native" type="file" accept=".json,application/json" disabled={busy}
      on:change={(event) => alignment = event.currentTarget.files?.[0] || null} />
    <label class="file-picker" for="yingmusic-alignment"><strong>Choose JSON</strong><span>{alignment?.name || 'No alignment selected'}</span></label>
    {#if alignment}
      <button type="button" disabled={busy} on:click={() => alignment = null}>Clear alignment</button>
      <label for="yingmusic-chunk">Chunk duration (seconds)</label>
      <input id="yingmusic-chunk" type="number" min="0.1" step="0.1" bind:value={chunkSeconds} disabled={busy} />
    {/if}
  </details>
</div>

<style>
  .singing-inputs { display: grid; gap: 8px; min-width: 0; }
  label { color: var(--muted); font-size: 12px; font-weight: 600; }
  label span { font-weight: 400; }
  details { display: grid; gap: 8px; }
  details p { color: var(--muted); font-size: 12px; }
  summary { cursor: pointer; }
</style>
