import type { AppDefinition } from '../types';

export default {
  id: 'subtitles',
  name: 'Audio to subtitles',
  description: 'Transcribe audio or video into editable subtitles with video preview and SRT/VTT export.',
  tasks: ['asr'],
  modes: ['offline'],
  load: () => import('./SubtitlesApp.svelte')
} satisfies AppDefinition;
