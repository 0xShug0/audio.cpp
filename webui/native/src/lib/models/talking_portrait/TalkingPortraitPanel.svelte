<script lang="ts">
  import { onMount } from 'svelte';
  import { browserDecodeToWav } from '$lib/audio';
  import { taskStreamEvents, uploadFile, uploadWav } from '$lib/api';
  import MediaPreview from '$lib/MediaPreview.svelte';
  import { prepareRgb24StreamOutput } from '$lib/media/rgb24_video';
  import type { CatalogEntry } from '$lib/types';
  import type { PanelRunContext, PanelRunOutcome, RegisterPanelRunner } from '$lib/models/panel_runner';

  export let busy = false;
  export let modelId = '';
  export let catalogEntries: CatalogEntry[] = [];
  export let sourceFile: File | null = null;
  export let setPanelRunner: RegisterPanelRunner = () => () => {};

  let portrait: File | null = null;
  let input: HTMLInputElement | null = null;
  $: label = catalogEntries.find(entry => entry.id === modelId)?.display_name || 'Talking portrait';

  async function run(context: PanelRunContext): Promise<PanelRunOutcome> {
    if (!portrait) throw context.warning('Choose a portrait image or reference video.');
    if (!sourceFile) throw context.warning('Choose the speech audio that will animate the portrait.');
    const reference = portrait;
    const drivingAudio = sourceFile;
    const referenceKey = reference.type.startsWith('video/') ? 'reference_video_file' : 'reference_image_file';
    await context.ensureLoaded('streaming');
    context.setStatus('Uploading portrait and speech audio...');
    const referencePath = await uploadFile(reference, context.signal);
    const audio = await uploadWav(await browserDecodeToWav(drivingAudio, 16000), context.signal);
    context.setStatus('Animating portrait...');
    const prepared = await prepareRgb24StreamOutput(taskStreamEvents({
      model: context.modelId,
      include_artifacts: true,
      request: { audio, options: { ...context.options, seed: context.seed, [referenceKey]: referencePath } }
    }, context.signal), drivingAudio, label, context.modelId);
    return { audio: null, text: prepared.warning, artifacts: prepared.artifacts, json: prepared.json };
  }

  onMount(() => setPanelRunner(run));
</script>

<div class="portrait-input">
  <p class="model-notice" role="note"><strong>CUDA performance:</strong> The standard path can run at roughly <strong>half the speed and use 2–3× the VRAM</strong>. Official prebuilts do <strong>not</strong> include cuDNN. With a cuDNN-enabled build, set <strong>Execution plan JSON</strong> to <code>{'{"renderer":{"impl":"cudnn"}}'}</code> and reload the model.</p>
  <label for="talking-portrait">Portrait image or video <span>required</span></label>
  <input bind:this={input} id="talking-portrait" class="file-native" type="file"
    accept="image/png,image/jpeg,image/bmp,video/*" disabled={busy}
    on:change={(event) => portrait = event.currentTarget.files?.[0] || null} />
  <label class="file-picker" for="talking-portrait"><strong>Choose portrait</strong><span>{portrait?.name || 'No portrait selected'}</span></label>
  <button type="button" disabled={!portrait || busy}
    on:click={() => { portrait = null; if (input) input.value = ''; }}>Clear portrait</button>
  <MediaPreview file={portrait} kind={portrait?.type.startsWith('video/') ? 'video' : 'image'} label="Portrait preview" />
  <p>Upload speech below. The model animates the supplied portrait and returns an MP4 with the driving audio.</p>
</div>

<style>
  .portrait-input { display: grid; gap: .5rem; min-width: 0; }
  .portrait-input > label:first-of-type { color: var(--muted); font-size: .75rem; font-weight: 600; }
  .portrait-input > label span { font-weight: 400; }
  .portrait-input button { justify-self: start; }
  .portrait-input > p:not(.model-notice) { color: var(--muted); font-size: .75rem; margin: 0; }
</style>
