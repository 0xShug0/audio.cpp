<script lang="ts">
  export let format: 'wav' | 'mp3';
  export let mode: 'cbr' | 'vbr';
  export let bitrate: number;
  export let quality: number;
  export let disabled: boolean;
</script>

<fieldset disabled={disabled}>
  <legend>Audio export</legend>
  <div class="choices">
    <label>Format
      <select bind:value={format}>
        <option value="wav">WAV</option>
        <option value="mp3">MP3</option>
      </select>
    </label>
    {#if format === 'mp3'}
      <label>Encoding
        <select bind:value={mode}>
          <option value="cbr">Constant (CBR)</option>
          <option value="vbr">Variable (VBR)</option>
        </select>
      </label>
      {#if mode === 'cbr'}
        <label>Bitrate
          <select bind:value={bitrate}>
            {#each [320, 256, 224, 192, 160, 128, 96, 64] as rate}
              <option value={rate}>{rate} kbps</option>
            {/each}
          </select>
        </label>
      {:else}
        <label>Quality
          <select bind:value={quality}>
            {#each [0,1,2,3,4,5,6,7,8,9] as level}
              <option value={level}>V{level}{level === 0 ? ' (best)' : level === 9 ? ' (smallest)' : ''}</option>
            {/each}
          </select>
        </label>
      {/if}
    {/if}
  </div>
  <p>Applies to downloads and auto-save. History keeps the original WAV.</p>
</fieldset>

<style>
  fieldset { min-width: 0; margin: 14px 0; padding: 12px 14px; border: 1px solid var(--line); border-radius: 10px; }
  legend { color: var(--text-strong); font-size: 13px; font-weight: 600; padding: 0 5px; }
  .choices { display: flex; flex-wrap: wrap; gap: 12px; }
  label { flex: 1 1 105px; margin: 0; font-size: 12px; }
  label:nth-child(2) { flex-basis: 148px; }
  select { width: 100%; margin-top: 5px; }
  p { color: var(--muted); font-size: 12px; line-height: 1.5; margin: 9px 0 0; }
</style>
