<script lang="ts">
  export let ace: boolean;
  export let streaming: boolean;
  export let busy: boolean;
  export let values: Record<string, unknown>;

  function updateInput(value: string) {
    if (ace) {
      values = { ...values, abc: value };
    } else {
      values = { ...values, semantic_codes: value, ...(value.trim() ? { cot: 'off' } : {}) };
    }
  }
</script>

<details class="studio-options">
  <summary>Score and semantic codes</summary>
  <fieldset disabled={busy}>
    {#if ace}
      <label class="toggle">
        <input id="param-generate_score" type="checkbox" checked={Boolean(values.generate_score)}
          on:change={event => values = { ...values, generate_score: event.currentTarget.checked }} />
        <span></span>Generate ABC score
      </label>
    {/if}
    <label for="music-import">{ace ? 'Load ABC score' : 'Load semantic codes'}</label>
    <input id="music-import" type="file" accept={ace ? '.abc,.txt' : '.json'}
      on:change={async event => {
        const input = event.currentTarget;
        const file = input.files?.[0];
        input.value = '';
        if (file) updateInput(await file.text());
      }} />
    <label for="music-input">{ace ? 'ABC score editor' : 'Semantic codes (JSON array)'}</label>
    <textarea id="music-input" rows="5" value={String((ace ? values.abc : values.semantic_codes) ?? '')}
      on:input={event => updateInput(event.currentTarget.value)}></textarea>
    <small>{ace ? 'A supplied score replaces automatic score generation. Clear it to generate a new score.'
      : 'Complete codes set the planning route to off. Clear any ABC input and use the original lyrics and style.'}</small>
    {#if !streaming}
      <label for="param-stop_after">Stop after</label>
      <select id="param-stop_after" value={String(values.stop_after ?? 'audio')}
        on:change={event => values = { ...values, stop_after: event.currentTarget.value }}>
        <option value="audio">Audio</option>
        <option value="abc">ABC score only</option>
        <option value="semantic">Semantic codes</option>
      </select>
      {#if values.stop_after === 'abc'}
        <small>{ace ? 'Generates a new score without rendering audio.' : 'Choose melody or full planning to generate a score.'}</small>
      {/if}
    {/if}
    <label class="toggle">
      <input id="param-export_semantic" type="checkbox" checked={Boolean(values.export_semantic)}
        on:change={event => values = { ...values, export_semantic: event.currentTarget.checked }} />
      <span></span>Export semantic codes
    </label>
  </fieldset>
</details>

<style>
  fieldset { display: grid; gap: .65rem; min-width: 0; border: 0; padding: .75rem 0; }
</style>
