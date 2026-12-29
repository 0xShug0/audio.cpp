<script lang="ts">
  import { onDestroy, onMount, tick } from 'svelte';
  import {
    Captions,
    Download,
    Merge,
    Pause,
    Play,
    Plus,
    RefreshCw,
    Scissors,
    Square,
    Trash2,
    Upload
  } from '@lucide/svelte';
  import { transcription, uploadWav } from '$lib/api';
  import { browserDecodeToWav } from '$lib/audio';
  import { catalog, parameterCatalog } from '$lib/catalog';
  import { loadModelChoices } from '$lib/model-settings/choices';
  import { ModelRuntime } from '$lib/model-settings/runtime';
  import type { ModelSettings } from '$lib/model-settings/types';
  import ModelChoice from '../tts/ModelChoice.svelte';
  import {
    buildCuesFromTranscript,
    createCueId,
    findActiveCueIndex,
    formatVttTimestamp,
    isVideoFile,
    mergeCueWithNext,
    mergeCueWithPrevious,
    parseTimestamp,
    roundMs,
    serializeSrt,
    serializeVtt,
    splitCueAtCursor,
    type SubtitleCue,
    type SubtitleTimingSource,
    type TranscriptDetailResponse
  } from './subtitles';

  export let busy = false;
  export let active = true;

  let root: HTMLElement;
  let mediaEl: HTMLMediaElement | null = null;
  let choices: ModelSettings[] = [];
  let asrModel: ModelSettings | null = null;
  let loading = true;

  let source: File | null = null;
  let mediaUrl = '';
  let mediaDuration = 0;
  let isVideo = false;

  let language = '';
  let maxChars = 42;
  let maxGapSec = 0.7;

  let status = '';
  let error = '';
  let aborter: AbortController | null = null;

  let lastResponse: TranscriptDetailResponse | null = null;
  let timingSource: SubtitleTimingSource = 'none';
  let timing: { wall_ms?: number; audio_duration_ms?: number; rtf?: number } = {};

  let cues: SubtitleCue[] = [];
  let generatedCues = '';
  let resegmentFocus: HTMLElement | null = null;
  let selectedIndex = -1;
  let playingCueIndex = -1;
  let playStopAt: number | null = null;
  let currentTime = 0;
  let mediaPlaying = false;

  const textareas = new Map<string, HTMLTextAreaElement>();

  $: if (!active && mediaEl && !mediaEl.paused) {
    mediaEl.pause();
    playingCueIndex = -1;
    playStopAt = null;
  }

  $: activePlaybackIndex = findActiveCueIndex(cues, currentTime);
  $: previewIndex = mediaPlaying
    ? activePlaybackIndex
    : selectedIndex >= 0 && selectedIndex < cues.length
      ? selectedIndex
      : activePlaybackIndex;
  $: previewText = previewIndex >= 0 && previewIndex < cues.length ? cues[previewIndex].text : '';

  $: baseFilename = source
    ? source.name.replace(/\.[^.]+$/, '') || 'subtitles'
    : 'subtitles';

  function bindTextarea(node: HTMLTextAreaElement, id: string) {
    textareas.set(id, node);
    return {
      update(nextId: string) {
        if (nextId !== id) {
          textareas.delete(id);
          id = nextId;
          textareas.set(id, node);
        }
      },
      destroy() {
        textareas.delete(id);
      }
    };
  }

  async function refreshChoices() {
    if (busy) return;
    loading = true;
    error = '';
    try {
      choices = await loadModelChoices();
      // Subtitles need word times, which models leave off by default.
      for (const choice of choices) {
        if (supportsReturnTimestamps(choice)) choice.request.options.return_timestamps = true;
      }
      if (asrModel && !choices.some((choice) => choice.id === asrModel!.id)) {
        asrModel = null;
      }
    } catch (e) {
      error = e instanceof Error ? e.message : String(e);
    } finally {
      loading = false;
    }
  }

  function handleFileChange(event: Event) {
    const input = event.currentTarget as HTMLInputElement;
    const file = input.files?.[0] || null;
    if (mediaUrl) {
      URL.revokeObjectURL(mediaUrl);
      mediaUrl = '';
    }
    source = file;
    isVideo = isVideoFile(file);
    mediaDuration = 0;
    currentTime = 0;
    mediaPlaying = false;
    playingCueIndex = -1;
    playStopAt = null;
    selectedIndex = -1;
    lastResponse = null;
    timingSource = 'none';
    timing = {};
    cues = [];
    generatedCues = '';
    error = '';
    status = '';
    if (file) {
      mediaUrl = URL.createObjectURL(file);
    }
  }

  function supportsReturnTimestamps(config: ModelSettings): boolean {
    const entry =
      catalog.find((e) => e.id === config.model.id) ||
      catalog.find((e) => e.family === config.model.family && e.task === config.model.task);
    if (entry?.request_options?.includes('return_timestamps')) return true;
    const params = parameterCatalog[config.model.id] || parameterCatalog[config.model.family] || [];
    return params.some((p) => p.name === 'return_timestamps');
  }

  async function generate() {
    if (busy || loading) return;
    if (!source || !asrModel) {
      error = 'Choose an audio or video file and an installed ASR model.';
      return;
    }
    busy = true;
    error = '';
    const controller = new AbortController();
    aborter = controller;
    const input = source;
    const config = structuredClone(asrModel);
    const langCode = language.trim() || config.request.language?.trim() || '';

    try {
      const signal = controller.signal;
      status = 'Preparing ASR model...';
      await new ModelRuntime(config, signal).prepare();
      signal.throwIfAborted();

      status = 'Extracting audio...';
      const wavBlob = await browserDecodeToWav(input);
      signal.throwIfAborted();

      status = 'Uploading audio...';
      const audio = await uploadWav(wavBlob, signal);
      signal.throwIfAborted();

      const options: Record<string, unknown> = { ...config.request.options };
      if (supportsReturnTimestamps(config)) {
        // Nemotron refuses word times for a translation: its text is not what was said.
        if ((options.template_name ?? 'default') !== 'default') options.return_timestamps = false;
        else if (options.return_timestamps === undefined) options.return_timestamps = true;
      }

      status = 'Transcribing...';
      const data = (await transcription(
        {
          model: config.model.id,
          audio,
          language: langCode || undefined,
          text: '',
          options
        },
        signal,
        true
      )) as TranscriptDetailResponse;
      signal.throwIfAborted();

      lastResponse = data;
      timing = data.timing || {};
      const built = buildCuesFromTranscript(data, { maxChars, maxGapSec }, mediaDuration);
      cues = built.cues;
      generatedCues = JSON.stringify(cues);
      timingSource = built.source;
      selectedIndex = cues.length > 0 ? 0 : -1;
      status = cues.length > 0
        ? `Generated ${cues.length} subtitle${cues.length === 1 ? '' : 's'}`
        : 'No speech detected';
    } catch (e) {
      if (controller.signal.aborted) {
        status = 'Cancelled';
      } else {
        error = e instanceof Error ? e.message : String(e);
        status = '';
      }
    } finally {
      busy = false;
      aborter = null;
    }
  }

  function rememberEditorFocus() {
    const focused = document.activeElement;
    resegmentFocus = focused instanceof HTMLElement && focused.closest('.cue-row') ? focused : null;
  }

  function resegment(event: MouseEvent) {
    const previousFocus = event.detail > 0 ? resegmentFocus : null;
    resegmentFocus = null;
    if (!lastResponse) return;
    if (JSON.stringify(cues) !== generatedCues &&
        !confirm('Reapply length and spacing? Your subtitle edits will be discarded.')) {
      previousFocus?.focus({ preventScroll: true });
      return;
    }
    const built = buildCuesFromTranscript(lastResponse, { maxChars, maxGapSec }, mediaDuration);
    cues = built.cues;
    generatedCues = JSON.stringify(cues);
    timingSource = built.source;
    selectedIndex = cues.length > 0 ? 0 : -1;
    playingCueIndex = -1;
    playStopAt = null;
    status = `Re-segmented into ${cues.length} subtitle${cues.length === 1 ? '' : 's'}`;
  }

  function previewCue(index: number) {
    if (index < 0 || index >= cues.length) return;
    selectedIndex = index;
    const cue = cues[index];
    if (mediaEl) {
      playingCueIndex = -1;
      playStopAt = null;
      mediaEl.currentTime = cue.start;
      currentTime = cue.start;
    }
  }

  async function togglePlayCue(index: number) {
    if (index < 0 || index >= cues.length || !mediaEl) return;
    selectedIndex = index;
    if (playingCueIndex === index && !mediaEl.paused) {
      mediaEl.pause();
      playingCueIndex = -1;
      playStopAt = null;
      return;
    }
    const cue = cues[index];
    playingCueIndex = index;
    playStopAt = cue.end > cue.start ? cue.end : null;
    mediaEl.currentTime = cue.start;
    currentTime = cue.start;
    try {
      await mediaEl.play();
    } catch (e) {
      playingCueIndex = -1;
      playStopAt = null;
      error = e instanceof Error ? e.message : String(e);
    }
  }

  function handleTimeUpdate() {
    if (!mediaEl) return;
    currentTime = mediaEl.currentTime;
    if (playStopAt !== null && currentTime >= playStopAt) {
      mediaEl.pause();
      mediaEl.currentTime = playStopAt;
      currentTime = playStopAt;
      playingCueIndex = -1;
      playStopAt = null;
    }
  }

  async function focusCueEditor(index: number, cursor: number) {
    await tick();
    if (index < 0 || index >= cues.length) return;
    selectedIndex = index;
    const el = textareas.get(cues[index].id);
    if (el) {
      el.focus();
      const clamped = Math.max(0, Math.min(el.value.length, cursor));
      el.setSelectionRange(clamped, clamped);
    }
    previewCue(index);
  }

  async function handleCueKeydown(event: KeyboardEvent, index: number) {
    if (event.isComposing) return;
    const el = event.currentTarget as HTMLTextAreaElement;
    const start = el.selectionStart ?? 0;
    const end = el.selectionEnd ?? 0;

    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault();
      const result = splitCueAtCursor(cues, index, start);
      if (result.changed) {
        cues = result.cues;
        await focusCueEditor(result.focusIndex, result.focusCursor);
      }
      return;
    }

    if (event.key === 'Backspace' && start === 0 && end === 0 && index > 0) {
      event.preventDefault();
      const result = mergeCueWithPrevious(cues, index);
      if (result.changed) {
        cues = result.cues;
        await focusCueEditor(result.focusIndex, result.focusCursor);
      }
      return;
    }

    if (event.key === 'Delete' && start === el.value.length && end === el.value.length && index < cues.length - 1) {
      event.preventDefault();
      const result = mergeCueWithNext(cues, index);
      if (result.changed) {
        cues = result.cues;
        await focusCueEditor(result.focusIndex, result.focusCursor);
      }
    }
  }

  async function splitCueAction(index: number) {
    if (index < 0 || index >= cues.length) return;
    const el = textareas.get(cues[index].id);
    const cursor = el && document.activeElement === el
      ? el.selectionStart
      : Math.floor(cues[index].text.length / 2);
    const result = splitCueAtCursor(cues, index, cursor);
    if (result.changed) {
      cues = result.cues;
      await focusCueEditor(result.focusIndex, result.focusCursor);
    }
  }

  async function mergeDownAction(index: number) {
    const result = mergeCueWithNext(cues, index);
    if (result.changed) {
      cues = result.cues;
      await focusCueEditor(result.focusIndex, result.focusCursor);
    }
  }

  function removeCue(index: number) {
    if (index < 0 || index >= cues.length) return;
    cues = [...cues.slice(0, index), ...cues.slice(index + 1)];
    if (selectedIndex >= cues.length) selectedIndex = cues.length - 1;
    if (playingCueIndex === index) {
      mediaEl?.pause();
      playingCueIndex = -1;
      playStopAt = null;
    }
  }

  async function addCue() {
    const prev = cues[cues.length - 1];
    const start = prev ? roundMs(prev.end) : roundMs(currentTime);
    const defaultEnd = roundMs(start + 2);
    const end = mediaDuration > 0 ? roundMs(Math.min(mediaDuration, Math.max(start, defaultEnd))) : defaultEnd;
    const cue: SubtitleCue = { id: createCueId(), start, end, text: '' };
    cues = [...cues, cue];
    await focusCueEditor(cues.length - 1, 0);
  }

  function updateCueTime(index: number, field: 'start' | 'end', raw: string) {
    const parsed = parseTimestamp(raw);
    if (parsed === null || index < 0 || index >= cues.length) return;
    const cue = cues[index];
    const nextStart = field === 'start' ? parsed : cue.start;
    const nextEnd = field === 'end' ? Math.max(nextStart, parsed) : Math.max(nextStart, cue.end);
    cues[index] = { ...cue, start: nextStart, end: nextEnd };
    cues = cues;
  }

  function downloadText(content: string, extension: 'srt' | 'vtt', mimeType: string) {
    if (!content) return;
    const blob = new Blob([content], { type: `${mimeType};charset=utf-8` });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `${baseFilename}.${extension}`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  onMount(refreshChoices);
  onDestroy(() => {
    aborter?.abort();
    if (mediaUrl) URL.revokeObjectURL(mediaUrl);
  });
</script>

<section class="subtitles-app" bind:this={root}>
  <header>
    <h1><Captions size={24} />Audio to subtitles</h1>
    <button
      type="button"
      disabled={busy || loading}
      on:click={refreshChoices}
      title="Refresh installed models"
      aria-label="Refresh installed models"
    ><RefreshCw size={17} /></button>
  </header>

  <div class="workspace">
    <div class="controls">
      <section class="media-section">
        <h2><Upload size={17} />Source audio or video</h2>
        <label>
          Audio or video file
          <input
            type="file"
            accept="audio/*,video/*"
            disabled={busy}
            on:change={handleFileChange}
          />
        </label>

        {#if mediaUrl}
          <div class="player-stage" class:video-stage={isVideo}>
            {#if isVideo}
              <!-- svelte-ignore a11y-media-has-caption -->
              <video
                bind:this={mediaEl}
                src={mediaUrl}
                controls
                playsinline
                on:loadedmetadata={() => { mediaDuration = mediaEl?.duration || 0; }}
                on:timeupdate={handleTimeUpdate}
                on:play={() => { mediaPlaying = true; }}
                on:pause={() => { mediaPlaying = false; playingCueIndex = -1; playStopAt = null; }}
                on:ended={() => { mediaPlaying = false; playingCueIndex = -1; playStopAt = null; }}
              ></video>
              {#if previewText}
                <div class="video-subtitle-overlay" aria-live="polite">
                  <span>{previewText}</span>
                </div>
              {/if}
            {:else}
              <audio
                bind:this={mediaEl}
                src={mediaUrl}
                controls
                on:loadedmetadata={() => { mediaDuration = mediaEl?.duration || 0; }}
                on:timeupdate={handleTimeUpdate}
                on:play={() => { mediaPlaying = true; }}
                on:pause={() => { mediaPlaying = false; playingCueIndex = -1; playStopAt = null; }}
                on:ended={() => { mediaPlaying = false; playingCueIndex = -1; playStopAt = null; }}
              ></audio>
              {#if previewText}
                <div class="audio-subtitle-preview" aria-live="polite">{previewText}</div>
              {/if}
            {/if}
          </div>
        {/if}
      </section>

      <section>
        <h2>Recognition model</h2>
        <ModelChoice
          label="ASR model"
          {choices}
          tasks={['asr']}
          bind:value={asrModel}
          disabled={busy || loading}
          onchange={() => {}}
        />
        <div class="field-row">
          <label>
            Language (optional)
            <input
              aria-label="Language"
              bind:value={language}
              disabled={busy}
              placeholder="Auto / model default"
            />
          </label>
        </div>
      </section>

      <section>
        <h2>Subtitle segmentation</h2>
        <div class="field-row">
          <label>
            Max subtitle length (chars)
            <input
              type="number"
              min="5"
              max="300"
              step="1"
              bind:value={maxChars}
              disabled={busy}
            />
          </label>
          <label>
            Spacing time (seconds)
            <input
              type="number"
              min="0.05"
              max="30"
              step="0.05"
              bind:value={maxGapSec}
              disabled={busy}
            />
          </label>
        </div>
        {#if lastResponse}
          <div class="resegment-row">
            <button type="button" disabled={busy} on:mousedown={rememberEditorFocus} on:click={resegment}>
              <RefreshCw size={14} />Apply length & spacing to transcript
            </button>
          </div>
        {/if}
      </section>

      <div class="actions">
        <button
          class="run"
          type="button"
          disabled={busy || loading || !source || !asrModel}
          on:click={generate}
        ><Play size={16} />Generate subtitles</button>
        {#if busy}
          <button type="button" on:click={() => aborter?.abort()}>
            <Square size={15} />Cancel
          </button>
        {/if}
        <span role="status">{loading ? 'Loading installed models...' : status}</span>
      </div>

      {#if error}<p role="alert">{error}</p>{/if}

      {#if timing.wall_ms !== undefined || timingSource !== 'none'}
        <dl class="metrics">
          {#if timingSource !== 'none'}
            <div>
              <dt>Timing source</dt>
              <dd>{timingSource === 'words' ? 'Word timestamps' : timingSource === 'segments' ? 'Segment timestamps' : 'Estimated from text'}</dd>
            </div>
          {/if}
          {#if timing.wall_ms !== undefined}
            <div><dt>Generation</dt><dd>{(timing.wall_ms / 1000).toFixed(2)} s</dd></div>
          {/if}
          {#if timing.audio_duration_ms !== undefined}
            <div><dt>Audio</dt><dd>{(timing.audio_duration_ms / 1000).toFixed(2)} s</dd></div>
          {/if}
          {#if timing.rtf !== undefined}
            <div><dt>RTF</dt><dd>{timing.rtf.toFixed(3)}</dd></div>
          {/if}
        </dl>
      {/if}
    </div>

    <section class="editor" aria-label="Subtitle editor">
      <div class="editor-header">
        <h2>Subtitles ({cues.length})</h2>
        <div class="editor-actions">
          <button type="button" disabled={busy} on:click={addCue}>
            <Plus size={14} />Add cue
          </button>
          <button
            type="button"
            disabled={!cues.length}
            on:click={() => downloadText(serializeSrt(cues), 'srt', 'application/x-subrip')}
          ><Download size={14} />SRT</button>
          <button
            type="button"
            disabled={!cues.length}
            on:click={() => downloadText(serializeVtt(cues), 'vtt', 'text/vtt')}
          ><Download size={14} />VTT</button>
        </div>
      </div>

      <p class="shortcuts-hint">
        Click a subtitle to preview on {isVideo ? 'video' : 'media'}. Press <kbd>Enter</kbd> to split at cursor,
        <kbd>Backspace</kbd> at start to merge backward, or <kbd>Delete</kbd> at end to merge forward.
      </p>

      {#if cues.length === 0}
        <p class="empty">No subtitles yet. Upload audio or video and click Generate subtitles, or add a cue manually.</p>
      {:else}
        <ol class="cue-list">
          {#each cues as cue, index (cue.id)}
            <li
              class="cue-row"
              class:selected={index === selectedIndex}
              class:active-playback={index === activePlaybackIndex && mediaPlaying}
            >
              <div class="cue-meta">
                <button
                  type="button"
                  class="cue-index"
                  on:click={() => previewCue(index)}
                  title="Seek and preview subtitle"
                >#{index + 1}</button>

                <button
                  type="button"
                  class="icon-btn"
                  disabled={!mediaUrl}
                  on:click={() => togglePlayCue(index)}
                  title={playingCueIndex === index ? 'Pause subtitle audio' : 'Play subtitle audio'}
                  aria-label={playingCueIndex === index ? `Pause subtitle ${index + 1}` : `Play subtitle ${index + 1}`}
                >
                  {#if playingCueIndex === index}
                    <Pause size={14} />
                  {:else}
                    <Play size={14} />
                  {/if}
                </button>

                <input
                  class="time-input"
                  aria-label={`Start time for subtitle ${index + 1}`}
                  value={formatVttTimestamp(cue.start)}
                  on:change={(e) => updateCueTime(index, 'start', e.currentTarget.value)}
                />
                <span class="time-sep">→</span>
                <input
                  class="time-input"
                  aria-label={`End time for subtitle ${index + 1}`}
                  value={formatVttTimestamp(cue.end)}
                  on:change={(e) => updateCueTime(index, 'end', e.currentTarget.value)}
                />

                <div class="cue-tools">
                  <button
                    type="button"
                    class="icon-btn"
                    on:click={() => splitCueAction(index)}
                    title="Split subtitle"
                    aria-label={`Split subtitle ${index + 1}`}
                  ><Scissors size={14} /></button>
                  <button
                    type="button"
                    class="icon-btn"
                    disabled={index >= cues.length - 1}
                    on:click={() => mergeDownAction(index)}
                    title="Merge with next subtitle"
                    aria-label={`Merge subtitle ${index + 1} with next`}
                  ><Merge size={14} /></button>
                  <button
                    type="button"
                    class="icon-btn danger"
                    on:click={() => removeCue(index)}
                    title="Delete subtitle"
                    aria-label={`Delete subtitle ${index + 1}`}
                  ><Trash2 size={14} /></button>
                </div>
              </div>

              <textarea
                use:bindTextarea={cue.id}
                rows="2"
                aria-label={`Subtitle ${index + 1} text`}
                bind:value={cue.text}
                on:focus={() => previewCue(index)}
                on:click={() => previewCue(index)}
                on:keydown={(e) => handleCueKeydown(e, index)}
              ></textarea>
            </li>
          {/each}
        </ol>
      {/if}
    </section>
  </div>
</section>

<style>
  .subtitles-app { max-width: 1320px; margin: 20px auto; }
  header, h1, h2, .actions, .editor-header, .editor-actions, .cue-meta, .cue-tools {
    display: flex;
    align-items: center;
    gap: 10px;
  }
  header { justify-content: space-between; margin-bottom: 24px; }
  h1 { margin: 0; font-size: 24px; }
  h2 { margin: 0 0 14px; font-size: 15px; }
  .editor-header { justify-content: space-between; margin-bottom: 10px; flex-wrap: wrap; }
  .editor-header h2 { margin: 0; }
  header button { width: 36px; height: 36px; padding: 0; flex-shrink: 0; justify-content: center; }

  .workspace { display: grid; grid-template-columns: minmax(320px, 460px) minmax(0, 1fr); gap: 32px; align-items: start; }
  .controls > section { border-bottom: 1px solid var(--line); padding: 0 0 20px; margin-bottom: 20px; }
  .editor { border-left: 1px solid var(--line); padding-left: 28px; min-width: 0; }

  label { display: grid; gap: 6px; margin: 0; font-size: 13px; color: var(--muted); min-width: 0; }
  input, textarea { width: 100%; min-width: 0; }
  input[type='file'] { font-size: 12px; }
  .field-row { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-top: 12px; }
  .resegment-row { margin-top: 12px; }

  .player-stage { margin-top: 14px; position: relative; }
  .video-stage { background: #000; border-radius: 10px; overflow: hidden; }
  video { width: 100%; max-height: 320px; display: block; background: #000; }
  audio { width: 100%; }

  .video-subtitle-overlay {
    position: absolute;
    left: 16px;
    right: 16px;
    bottom: 46px;
    display: flex;
    justify-content: center;
    pointer-events: none;
    text-align: center;
  }
  .video-subtitle-overlay span {
    background: rgba(0, 0, 0, 0.78);
    color: #fff;
    padding: 5px 12px;
    border-radius: 6px;
    font-size: 15px;
    line-height: 1.4;
    max-width: 95%;
    white-space: pre-wrap;
    text-shadow: 0 1px 2px rgba(0, 0, 0, 0.85);
  }
  .audio-subtitle-preview {
    margin-top: 10px;
    padding: 10px 14px;
    border-radius: 8px;
    background: var(--panel);
    border: 1px solid var(--line);
    font-size: 14px;
    line-height: 1.5;
    text-align: center;
    white-space: pre-wrap;
  }

  .actions, .editor-actions { flex-wrap: wrap; }
  .actions span, .empty, dt, .shortcuts-hint { color: var(--muted); font-size: 12px; }
  .shortcuts-hint { margin: 0 0 14px; line-height: 1.6; }
  kbd {
    padding: 1px 5px;
    border-radius: 4px;
    border: 1px solid var(--line);
    background: var(--panel);
    font-size: 11px;
    font-family: inherit;
  }
  [role='alert'] { color: var(--danger); overflow-wrap: anywhere; }

  .metrics { display: flex; flex-wrap: wrap; gap: 20px; margin: 18px 0 0; }
  .metrics dd { margin: 4px 0 0; font-size: 13px; font-variant-numeric: tabular-nums; }

  .cue-list { list-style: none; padding: 0; margin: 0; display: grid; gap: 10px; max-height: 70vh; overflow-y: auto; padding-right: 4px; }
  .cue-row {
    border: 1px solid var(--line);
    border-radius: 10px;
    padding: 10px 12px;
    background: var(--panel);
    display: grid;
    gap: 8px;
  }
  .cue-row.selected { border-color: var(--cyan); }
  .cue-row.active-playback { box-shadow: 0 0 0 1px var(--cyan); }
  .cue-meta { flex-wrap: wrap; gap: 6px; }
  .cue-index { font-size: 12px; font-variant-numeric: tabular-nums; padding: 3px 8px; }
  .time-input { width: 108px; font-size: 12px; font-variant-numeric: tabular-nums; padding: 4px 6px; }
  .time-sep { color: var(--muted); font-size: 12px; }
  .cue-tools { margin-left: auto; gap: 4px; }
  .icon-btn { width: 28px; height: 28px; padding: 0; display: inline-flex; align-items: center; justify-content: center; }
  .icon-btn.danger:hover { color: var(--danger); }
  .cue-row textarea { resize: vertical; line-height: 1.5; font-size: 14px; }

  @media (max-width: 900px) {
    .workspace { grid-template-columns: minmax(0, 1fr); gap: 24px; }
    .editor { border-left: 0; border-top: 1px solid var(--line); padding: 20px 0 0; }
    h1 { font-size: 20px; }
  }
</style>
