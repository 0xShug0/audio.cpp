<script lang="ts">
  import { tinyAsrPack } from '$lib/catalog';
  import { onMount } from 'svelte';
  import type { CatalogEntry, InstallPackageChoice } from '$lib/types';
  import { History, ChevronDown } from '@lucide/svelte';
  import type { ModelInstallJob, ModelPackageSize } from '$lib/api';
  import {
    MODEL_LIBRARY_SORT_OPTIONS,
    formatModelAddedBadge,
    modelReleaseTag,
    parseModelLibrarySort,
    sortModeLabel,
    sortModelGroups,
    type ModelLibrarySort
  } from '$lib/model_library_sort';

  export let groups: { family: string; label: string; entries: CatalogEntry[] }[];
  export let serverVersion: string | undefined;
  export let packageSizes: Record<string, ModelPackageSize>;
  export let installJobs: Record<string, ModelInstallJob>;
  export let packageSizeState: string;
  export let modelsFolderInput: string;
  export let modelsFolder: string;
  export let modelsFolderHistory: string[] = [];
  export let defaultModelsFolder: string;
  export let applyingModelsFolder: boolean;
  export let modelsFolderIsDefault: boolean;
  export let openFolderBrowser: () => unknown;
  export let applyModelsFolder: (reset: boolean) => unknown;
  export let installPackage: (entry: CatalogEntry, choice: InstallPackageChoice, overwrite?: boolean) => unknown;
  export let removePackage: (entry: CatalogEntry, choice: InstallPackageChoice) => unknown;
  export let stopPackageDownload: (entry: CatalogEntry, job: ModelInstallJob) => unknown;
  export let cleanPartialDownload: (entry: CatalogEntry, job: ModelInstallJob) => unknown;
  export let dismissInstallFailure: (job: ModelInstallJob) => unknown = () => {};
  export let openModel: (entry: CatalogEntry, choice?: InstallPackageChoice) => void;
  export let taskLabel: (entry: CatalogEntry) => string;
  export let formatBytes: (value: number) => string;
  export let installProgressLabel: (job: ModelInstallJob) => string;
  export let workflowForEntry: (entry: CatalogEntry) => string;
  export let workflows: { id: string; label: string }[];

  export let search = '';
  export let task = '';
  let installation = 'all';
  const SORT_STORAGE_KEY = 'audiocpp.ui.modelLibrarySort';
  let sort: ModelLibrarySort = 'alpha';
  let sortInitialized = false;
  let choices: Record<string, string> = {};

  onMount(() => {
    try {
      sort = parseModelLibrarySort(localStorage.getItem(SORT_STORAGE_KEY));
    } catch {
      sort = 'alpha';
    }
    sortInitialized = true;
  });

  $: if (sortInitialized) {
    try {
      localStorage.setItem(SORT_STORAGE_KEY, sort);
    } catch {
      // Ignore storage failures in restricted browser modes.
    }
  }
  const active = (job?: ModelInstallJob) => !!job && ['queued', 'running', 'cancelling'].includes(job.state);
  function packageStatus(choice: InstallPackageChoice, sizes: Record<string, ModelPackageSize>, jobs: Record<string, ModelInstallJob>, sizeState: string) {
    if (sizes[choice.id]?.installed) return 'Installed';
    const job = jobs[choice.id];
    if (active(job)) return job.state === 'queued' ? 'Queued' : job.state === 'cancelling' ? 'Stopping' : 'Downloading';
    if (job && ['failed', 'cancelled'].includes(job.state)) return job.state === 'failed' ? 'Download failed' : 'Incomplete';
    if (!sizes[choice.id]) return sizeState === 'failed' ? 'Status unavailable' : 'Checking';
    return 'Not installed';
  }
  function hasUpdate(size?: ModelPackageSize) {
    return size?.installed && size.version_state === 'update_available';
  }
  function installedCount(entries: CatalogEntry[], sizes: Record<string, ModelPackageSize>) {
    return new Set(entries.flatMap((e) => (e.install_packages || []).filter((p) => sizes[p.id]?.installed).map((p) => p.id))).size;
  }
  $: filteredGroups = groups.map((group) => ({ ...group, entries: group.entries.filter((entry) => {
    const tagText = entry.added_date ? `${entry.added_date} ${modelReleaseTag(entry, serverVersion)}` : '';
    const matches = `${group.label} ${entry.display_name} ${entry.family} ${tagText}`.toLowerCase().includes(search.trim().toLowerCase());
    if (!matches || (task && workflowForEntry(entry) !== task)) return false;
    if (installation === 'all') return true;
    if (installation === 'updates') return entry.install_packages?.some((p) => hasUpdate(packageSizes[p.id]));
    const installed = installedCount([entry], packageSizes) > 0;
    const known = !!entry.install_packages?.length && entry.install_packages.every((p) => !!packageSizes[p.id]);
    return installation === 'installed' ? installed : known && !installed;
  }) })).filter((g) => g.entries.length);
  $: visibleGroups = sortModelGroups(filteredGroups, sort);
  function packageSizeNote(size: ModelPackageSize | undefined) {
    if (size?.size_bytes) return `${formatBytes(size.size_bytes)} download`;
    if (size?.state === 'gated') return size.message?.trim() || 'Hugging Face access required';
    if (size?.state === 'error' && size.message?.trim()) return `Size check failed: ${size.message.trim()}`;
    return 'Download size unavailable';
  }
  function failureReason(job: ModelInstallJob) {
    return job.message?.trim() || 'Model installation failed';
  }
  function findJobOwner(packageId: string) {
    for (const group of groups) {
      for (const entry of group.entries) {
        const choice = entry.install_packages?.find((candidate) => candidate.id === packageId);
        if (choice) return { entry, choice };
      }
    }
    return undefined;
  }
  $: activeDownloads = Object.values(installJobs).filter(active);
  $: failedDownloads = Object.values(installJobs).filter((job) => job.state === 'failed');
</script>

<section class="library" aria-label="Model library">
  <header class="library-heading"><div><h1>Model Library</h1><span>{groups.reduce((n, g) => n + g.entries.length, 0)} models · {installedCount(groups.flatMap((g) => g.entries), packageSizes)} packages installed</span></div>
    {#if activeDownloads.length || failedDownloads.length}
      <div class="download-badges">
        {#if activeDownloads.length}<span class="download-count">{activeDownloads.length} active {activeDownloads.length === 1 ? 'download' : 'downloads'}</span>{/if}
        {#if failedDownloads.length}<span class="download-count failed">{failedDownloads.length} failed {failedDownloads.length === 1 ? 'download' : 'downloads'}</span>{/if}
      </div>
    {/if}
  </header>
  <details class="folder-settings"><summary>Models folder <span>{modelsFolder || defaultModelsFolder}</span></summary>
    <div class="folder-editor"><label class="folder-path">Folder path<input aria-label="Models folder path" bind:value={modelsFolderInput} placeholder={defaultModelsFolder} /></label>
      <button disabled={applyingModelsFolder} on:click={() => openFolderBrowser()}>Browse</button>
      <button disabled={applyingModelsFolder || !modelsFolderInput.trim() || modelsFolderInput.trim() === modelsFolder} on:click={() => applyModelsFolder(false)}>Apply</button>
      <button disabled={applyingModelsFolder || modelsFolderIsDefault} on:click={() => applyModelsFolder(true)}>Use default</button></div>
    <div class="folder-history">
      <div class="history-picker">
        <History size={16} aria-hidden="true" />
        <select aria-label="Recent folders" aria-describedby="folder-history-hint" disabled={applyingModelsFolder || !modelsFolderHistory.length}
          value="" on:change={(event) => {
            modelsFolderInput = event.currentTarget.value;
            event.currentTarget.value = '';
          }}>
          <option value="" disabled>Recent folders</option>
          {#each modelsFolderHistory as path}<option value={path}>{path}</option>{/each}
        </select>
        <ChevronDown size={14} aria-hidden="true" />
      </div>
      <p id="folder-history-hint">Choose a recent path, then Apply to switch folders.</p>
    </div>
  </details>
  <div class="filters">
    <input type="search" aria-label="Search models" placeholder="Search models, families, or release tags" bind:value={search} />
    <select aria-label="Task" bind:value={task}><option value="">All tasks</option>{#each workflows as w}<option value={w.id}>{w.label}</option>{/each}</select>
    <select aria-label="Installation status" bind:value={installation}><option value="all">All models</option><option value="installed">Installed</option><option value="missing">Not installed</option><option value="updates">Update available</option></select>
    <select aria-label="Sort models" bind:value={sort}>{#each MODEL_LIBRARY_SORT_OPTIONS as option}<option value={option.id}>{option.label}</option>{/each}</select>
  </div>
  <div class="result-count">{visibleGroups.reduce((n, g) => n + g.entries.length, 0)} models · {sortModeLabel(sort)}</div>
  {#if activeDownloads.length || failedDownloads.length}
    <details class="downloads" open><summary>Downloads</summary>{#each activeDownloads as job (job.id)}
      {@const owner = findJobOwner(job.id)}
      <div class="download-row"><span>{owner ? `${owner.entry.display_name} · ${owner.choice.label}` : job.id}</span><span>{installProgressLabel(job)}</span>{#if owner}<button disabled={job.state === 'cancelling'} on:click={() => stopPackageDownload(owner.entry, job)}>Stop</button>{/if}</div>
    {/each}{#each failedDownloads as job (job.id)}
      {@const owner = findJobOwner(job.id)}
      <div class="download-row failed" role="alert">
        <div class="download-failure-info">
          <strong>{owner ? `${owner.entry.display_name} · ${owner.choice.label}` : job.id} — {installProgressLabel(job)}</strong>
          <p class="failure-reason">{failureReason(job)}</p>
        </div>
        <div class="download-row-actions">
          {#if owner}<button on:click={() => installPackage(owner.entry, owner.choice)}>Retry</button>{/if}
          <button on:click={() => dismissInstallFailure(job)}>Dismiss</button>
        </div>
      </div>
    {/each}</details>
  {/if}
  {#each visibleGroups as group (group.family)}
    <section class="family">
      {#if group.entries.length > 1}<header><h2>{group.label}</h2><span class:installed={installedCount(group.entries, packageSizes) > 0}>{installedCount(group.entries, packageSizes) ? `${installedCount(group.entries, packageSizes)} package${installedCount(group.entries, packageSizes) === 1 ? '' : 's'} installed` : group.entries.every((e) => !e.install_packages?.length) ? 'Manual setup' : group.entries.some((e) => e.install_packages?.some((p) => !packageSizes[p.id])) ? 'Status pending' : 'Not installed'}</span></header>{/if}
      {#each group.entries as entry (entry.id)}
        {@const packageCount = new Set((entry.install_packages || []).map((p) => p.id)).size}
        {@const packages = installation === 'updates'
          ? entry.install_packages?.filter((p) => hasUpdate(packageSizes[p.id])) || []
          : entry.install_packages || []}
        {@const choice = packages.find((p) => p.id === choices[entry.id]) || packages.find((p) => packageSizes[p.id]?.installed) || packages[0]}
        {@const pack = entry.family === 'tinyasr' && choice ? tinyAsrPack(choice.path) : ''}
        {@const job = choice ? installJobs[choice.id] : undefined}
        {@const installed = choice && packageSizes[choice.id]?.installed}
        {@const busy = group.entries.some((e) => e.install_packages?.some((p) => active(installJobs[p.id])))}
        {@const addedBadge = formatModelAddedBadge(entry, serverVersion)}
        <div class="model-row">
          <div class="identity"><strong>{entry.display_name}</strong><span>{taskLabel(entry)}</span>{#if addedBadge}<span class="added-meta">{addedBadge}</span>{/if}{#if packageCount && entry.install_packages?.every((p) => !!packageSizes[p.id])}<span>{installedCount([entry], packageSizes)} of {packageCount} packages installed</span>{/if}</div>
          {#if choice}
            <div class="package">
              {#if pack}
                <label for="tinyasr-pack">Language pack</label>
                <select id="tinyasr-pack" value={pack} on:change={(event) => {
                  const variants = packages.filter(p => tinyAsrPack(p.path) === event.currentTarget.value);
                  choices = { ...choices, [entry.id]: (variants.find(p => packageSizes[p.id]?.installed) || variants[0]).id };
                }}>
                  {#each [...new Set(packages.map(p => tinyAsrPack(p.path)))] as name}
                    <option value={name}>{name.toUpperCase()}</option>
                  {/each}
                </select>
              {/if}
              <label for={`package-${entry.id}`}>{pack ? 'Precision' : `Package (${installation === 'updates' ? packages.length : packageCount})`}</label><select id={`package-${entry.id}`} value={choice.id} on:change={(event) => choices = { ...choices, [entry.id]: event.currentTarget.value }}>
              {#each packages.filter(p => !pack || tinyAsrPack(p.path) === pack) as p}<option value={p.id}>{pack ? p.precision.toUpperCase() : p.label} · {packageStatus(p, packageSizes, installJobs, packageSizeState)}</option>{/each}
            </select><span class:size-warning={packageSizes[choice.id]?.state === 'gated' || packageSizes[choice.id]?.state === 'error'}>{packageSizeNote(packageSizes[choice.id])}</span></div>
            <div class="state" class:installed><strong>{installed ? '✓ Installed' : packageStatus(choice, packageSizes, installJobs, packageSizeState)}</strong>{#if hasUpdate(packageSizes[choice.id])}<span>Update available</span>{/if}</div>
            <div class="actions"><button class="primary" disabled={!installed && (active(job) || !packageSizes[choice.id])} on:click={() => installed ? openModel(entry, choice) : installPackage(entry, choice)}>{installed ? 'Open in Studio' : 'Download'}</button>
              {#if installed}<details class="manage"><summary aria-label={`Manage ${entry.display_name}`}>Manage</summary><div>{#if packageSizes[choice.id]?.version_state === 'update_available'}<button disabled={busy} on:click={() => installPackage(entry, choice, true)}>Update</button>{/if}<button disabled={busy} on:click={() => removePackage(entry, choice)}>Remove</button></div></details>{/if}
            </div>
            {#if job && !['complete', 'cleaned'].includes(job.state)}
              <div class="job" class:failed={job.state === 'failed'} role={job.state === 'failed' ? 'alert' : undefined}>
                <span class="job-status">{installProgressLabel(job)}</span>
                {#if active(job)}<progress max="100" value={job.progress_percent >= 0 ? job.progress_percent : undefined}></progress>{/if}
                <p class="job-message">{job.state === 'failed' ? failureReason(job) : job.message}</p>
                <div class="job-actions">
                  {#if active(job)}
                    <button disabled={job.state === 'cancelling'} on:click={() => stopPackageDownload(entry, job)}>Stop download</button>
                  {:else}
                    <button on:click={() => cleanPartialDownload(entry, job)}>Clean partial download</button>
                    {#if job.state === 'failed'}<button on:click={() => dismissInstallFailure(job)}>Dismiss</button>{/if}
                  {/if}
                </div>
              </div>
            {/if}
          {:else}<span class="state">Manual setup</span><div class="actions">{#if entry.weights_url}<a href={entry.weights_url} target="_blank" rel="noreferrer">View weights ↗</a>{/if}<button on:click={() => openModel(entry)}>Open in Studio</button></div>{/if}
        </div>
      {/each}
    </section>
  {:else}<div class="empty">No models match these filters.<button on:click={() => { search = ''; task = ''; installation = 'all'; }}>Clear filters</button></div>{/each}
</section>

<style>
  .library { max-width: 1400px; margin: 0 auto; letter-spacing: 0; }
  .library-heading, .family > header { display: flex; align-items: center; justify-content: space-between; gap: 16px; }
  h1 { font-size: 26px; margin: 0 0 8px; } h2 { font-size: 16px; margin: 0; }
  .library-heading { padding: 20px 0; } .library-heading span, .result-count, .identity span, .package span, .package label, .state span { color: var(--muted); font-size: 13px; }
  .folder-settings { border-bottom: 1px solid var(--line); padding: 12px 0; }
  summary { cursor: pointer; font-size: 13px; } summary span { color: var(--muted); margin-left: 12px; overflow-wrap: anywhere; }
  .folder-editor { display: flex; align-items: flex-end; gap: 8px; padding: 16px 0; clear: both; }
  .folder-path { display: grid; gap: 8px; flex: 1; min-width: 0; color: var(--muted); font-size: 12px; }
  .folder-path input { width: 100%; min-width: 0; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  .folder-history { display: flex; align-items: center; flex-wrap: wrap; gap: 12px; padding: 14px 0 8px; border-top: 1px solid var(--line); min-width: 0; }
  .history-picker { position: relative; width: 210px; max-width: 100%; flex-shrink: 0; color: var(--cyan); }
  .history-picker :global(svg) { position: absolute; top: 50%; transform: translateY(-50%); pointer-events: none; }
  .history-picker :global(svg:first-child) { left: 12px; }
  .history-picker :global(svg:last-child) { right: 12px; }
  .history-picker select { appearance: none; width: 100%; min-width: 0; padding: 8px 34px 8px 38px; color: var(--cyan); background: var(--active-bg); border-color: var(--active-border); font-weight: 600; cursor: pointer; }
  .history-picker select:hover:not(:disabled) { border-color: var(--cyan); }
  .history-picker select:focus-visible { outline: 2px solid var(--cyan); outline-offset: 3px; }
  .history-picker select:disabled { cursor: default; color: var(--muted); }
  .folder-history p { margin: 0; color: var(--muted); font-size: 12px; line-height: 1.6; }
  .filters { display: grid; grid-template-columns: minmax(180px, 1fr) 200px 160px 185px; gap: 12px; padding: 24px 0 12px; }
  input, select, button { font-size: 13px; min-height: 38px; border-radius: 6px; letter-spacing: 0; }
  .result-count { padding-bottom: 16px; } .family { margin: 0; }
  .family > header { margin-top: 12px; padding: 14px 12px; background: var(--panel); } .family > header > span { font-size: 12px; color: var(--muted); }
  .model-row { display: grid; grid-template-columns: minmax(170px, 1fr) minmax(160px, 240px) 150px 180px; align-items: center; gap: 20px; padding: 18px 12px; border-bottom: 1px solid var(--line); }
  .identity, .package, .state { display: grid; gap: 6px; min-width: 0; } .identity strong { font-size: 14px; overflow-wrap: anywhere; } .identity .added-meta { font-size: 12px; font-variant-numeric: tabular-nums; } .package select { width: 100%; }
  .state { font-size: 13px; } .installed, .family > header > .installed { color: var(--green, #a6e3a1); }
  .actions { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; } .primary { width: 100%; }
  .manage > div { display: flex; gap: 8px; padding-top: 8px; } .job { grid-column: 1/-1; font-size: 13px; overflow-wrap: anywhere; }
  .job.failed { padding: 12px; border: 1px solid var(--danger); border-radius: 6px; background: color-mix(in srgb, var(--danger) 8%, transparent); }
  .job-status { font-weight: 600; } .job-message { margin: 6px 0 10px; line-height: 1.5; }
  .job-actions, .download-row-actions, .download-badges { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
  .download-failure-info { flex: 1; min-width: 0; display: grid; gap: 4px; } .failure-reason { margin: 0; line-height: 1.45; }
  .size-warning { color: var(--danger); }
  progress { display: block; width: 100%; height: 6px; margin-top: 10px; accent-color: var(--cyan); } .failed { color: var(--danger); }
  .downloads { padding: 12px; border: 1px solid var(--line); margin-bottom: 20px; } .download-row { display: flex; gap: 16px; align-items: center; padding-top: 10px; font-size: 13px; } .download-row span:first-child { flex: 1; }
  .empty { padding: 48px 0; display: grid; justify-items: center; gap: 16px; }
  @media (max-width: 1050px) { .model-row { grid-template-columns: minmax(140px, 1fr) minmax(150px, 1fr); } .actions { justify-self: end; } .filters { grid-template-columns: 1fr 1fr; } .filters input { grid-column: 1/-1; } }
  @media (max-width: 600px) { .model-row { grid-template-columns: 1fr; gap: 12px; } .actions { justify-self: stretch; } .family > header, .library-heading { align-items: start; flex-direction: column; } .folder-editor { flex-wrap: wrap; } .folder-editor .folder-path { flex-basis: 100%; } .filters { grid-template-columns: minmax(0, 1fr); } .download-row { flex-wrap: wrap; } }
</style>
