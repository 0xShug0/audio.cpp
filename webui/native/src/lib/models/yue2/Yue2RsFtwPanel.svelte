<script lang="ts">
  import type { Translator } from '$lib/i18n';
  import type { ParamSpec } from '$lib/types';

  export let lyrics = '';
  export let busy = false;
  export let paramSpecs: ParamSpec[] = [];
  export let advancedValues: Record<string, unknown> = {};
  export let tr: Translator = (key, _values, fallback = key) => fallback;
  export let localizedParameterText:
    (spec: ParamSpec, field: 'label' | 'info' | 'placeholder', translate?: Translator) => string =
      (spec, field) => field === 'label' ? spec.name : '';
  export let setParameterValue: (spec: ParamSpec, value: unknown) => void = () => {};

  const coreNames = ['style', 'cot', 'guidance_scale', 'lyrics_guidance_scale', 'num_inference_steps'];
  $: groups = [
    { label: 'Song controls', specs: paramSpecs.filter(spec => coreNames.includes(spec.name)) },
    { label: 'Planning, sampling and adapters', specs: paramSpecs.filter(spec => !coreNames.includes(spec.name)) }
  ];
</script>

<section class="rs-ftw-form">
  <label for="lyrics">{tr('request.lyrics')} <span>{tr('request.optional')}</span></label>
  <textarea id="lyrics" rows="5" bind:value={lyrics} disabled={busy}
    placeholder="[Verse]&#10;...&#10;[Chorus]&#10;..."></textarea>
  <small>Leave lyrics empty for instrumental generation.</small>

  {#each groups as group, index}
    <details open={index === 0}>
      <summary>{group.label}</summary>
      <div class="rs-ftw-grid">
        {#each group.specs as spec}
          <div class:wide={spec.type === 'text'}>
            <label for={'param-' + spec.name}>{localizedParameterText(spec, 'label', tr)}</label>
            {#if spec.type === 'choice'}
              <select id={'param-' + spec.name} disabled={busy} value={String(advancedValues[spec.name] ?? '')}
                on:change={(event) => setParameterValue(spec, event.currentTarget.value)}>
                {#each spec.choices || [] as choice}<option value={choice}>{choice}</option>{/each}
              </select>
            {:else if spec.type === 'slider'}
              <div class="rs-ftw-range">
                <input id={'param-' + spec.name} type="range" disabled={busy} min={spec.minimum} max={spec.maximum} step={spec.step}
                  value={Number(advancedValues[spec.name] ?? spec.default)}
                  on:input={(event) => setParameterValue(spec, event.currentTarget.valueAsNumber)} />
                <output>{String(advancedValues[spec.name])}</output>
              </div>
            {:else}
              <input id={'param-' + spec.name} type={spec.type === 'number' ? 'number' : 'text'} disabled={busy}
                min={spec.minimum} max={spec.maximum} step={spec.step}
                value={String(advancedValues[spec.name] ?? '')}
                placeholder={localizedParameterText(spec, 'placeholder', tr)}
                on:input={(event) => setParameterValue(spec, spec.type !== 'number' ? event.currentTarget.value
                  : event.currentTarget.value === '' ? '' : event.currentTarget.valueAsNumber)} />
            {/if}
            {#if localizedParameterText(spec, 'info', tr)}<small>{localizedParameterText(spec, 'info', tr)}</small>{/if}
          </div>
        {/each}
      </div>
    </details>
  {/each}
</section>

<style>
  .rs-ftw-form { display: grid; gap: 10px; }
  .rs-ftw-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; padding-top: 12px; }
  .rs-ftw-grid > div { display: grid; gap: 6px; }
  .wide { grid-column: 1 / -1; }
  .rs-ftw-range { display: flex; align-items: center; gap: 10px; }
  @media (max-width: 640px) { .rs-ftw-grid { grid-template-columns: 1fr; } }
</style>
