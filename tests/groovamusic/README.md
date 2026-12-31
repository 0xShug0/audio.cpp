# GroovaMusic checkpoint validation

Enable model tests and build the Debug target `groovamusic_lifecycle`. Supply a converted F16 or Q8_0 package. Use a different output folder and log per run.

```bash
build/debug/bin/groovamusic_lifecycle --backend cuda --model "$MODEL" \
  --cases tests/groovamusic/lifecycle.json --log --log-file lifecycle.log \
  --session-option groovamusic.vae_tile_frames=16 \
  --session-option groovamusic.vae_tile_overlap_frames=50
```

Repeat with zero context. Matching the offline tile and streaming packet at 16 frames is intentional. The test compares the same windows, including an exact boundary without right context. It also checks callback cancellation, retry, a partial tail, grow policy, invalid settings, planning and a recreated session.

Run `offline.json` and `streaming.json` with the default session settings to exercise fixed 60- and 120-second workloads. Use `songs.json` for original English and Mandarin lyrics with natural stopping. For streaming vocals, set `streaming` to true on every case. Add `--out-dir` for float WAVs. Exclude the first request from RTF and TTFA. Compare the returned packet sequence with the collected result and use independent transcription to check lyrics. Across precisions or cache shapes, assess the actual content rather than requiring identical samples.
