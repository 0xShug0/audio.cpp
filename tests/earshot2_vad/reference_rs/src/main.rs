//! Dump upstream Earshot per-frame scores and default segments as JSON.
//!
//! Usage: earshot2_reference <16 kHz mono wav> [--bench <repeats>]
//!
//! "scores_q15" and "segments" come from the scalar predictor with the scalar
//! float preprocessor. That pair uses no FMA, so it gives the same bits on every
//! machine, and audio.cpp reproduces it exactly. "default_q15" comes from
//! "Detector::default()", which picks SIMD code for the CPU at run time; with
//! FMA its features, and so its scores, can differ slightly.
//!
//! "bench_ms" times that default detector frame by frame (best of the repeats),
//! and "bench_kernels_ms" each x86 kernel set the CPU supports.

use std::time::Instant;

use earshot::{
	Detector, FRAME_SIZE, FloatPreprocessor, Predictor, Preprocessor, ScalarPredictor, SegmenterOptions, segments_with_detector
};

fn read_wav(path: &str) -> Vec<f32> {
	let mut reader = hound::WavReader::open(path).expect("open wav");
	let spec = reader.spec();
	assert_eq!(spec.sample_rate, 16_000, "reference expects 16 kHz audio");
	assert_eq!(spec.channels, 1, "reference expects mono audio");
	match spec.sample_format {
		hound::SampleFormat::Int => {
			let scale = (1u32 << (spec.bits_per_sample - 1)) as f32;
			reader.samples::<i32>().map(|s| s.expect("sample") as f32 / scale).collect()
		}
		hound::SampleFormat::Float => reader.samples::<f32>().map(|s| s.expect("sample")).collect()
	}
}

fn exact_detector() -> Detector<ScalarPredictor, FloatPreprocessor> {
	Detector::with_preprocessor(ScalarPredictor::new(), FloatPreprocessor::new())
}

fn join<T: ToString>(values: impl Iterator<Item = T>) -> String {
	values.map(|v| v.to_string()).collect::<Vec<_>>().join(",")
}

/// Best time in milliseconds of `repeats` passes over the audio, frame by frame.
fn bench<P: Predictor, Q: Preprocessor>(audio: &[f32], repeats: usize, make: impl Fn() -> Detector<P, Q>) -> f64 {
	let mut best = f64::INFINITY;
	for _ in 0..repeats {
		let start = Instant::now();
		let mut detector = make();
		let mut sink = 0u32;
		for frame in audio.chunks_exact(FRAME_SIZE) {
			sink += detector.predict(frame).as_q15() as u32;
		}
		std::hint::black_box(sink);
		best = best.min(start.elapsed().as_secs_f64() * 1000.0);
	}
	if repeats == 0 { 0.0 } else { best }
}

#[cfg(target_arch = "x86_64")]
fn bench_kernels(audio: &[f32], repeats: usize) -> Vec<(&'static str, f64)> {
	use earshot::{AVX2Predictor, AVX2Preprocessor, AVX512Predictor, AVX512Preprocessor, SSEPredictor, SSEPreprocessor};
	let mut out = vec![("sse", bench(audio, repeats, || Detector::with_preprocessor(SSEPredictor::new(), SSEPreprocessor::new())))];
	if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
		out.push(("avx2", bench(audio, repeats, || Detector::with_preprocessor(AVX2Predictor::new(), AVX2Preprocessor::<true>::new()))));
	}
	if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") {
		out.push(("avx512", bench(audio, repeats, || Detector::with_preprocessor(AVX512Predictor::new(), AVX512Preprocessor::new()))));
	}
	out
}

#[cfg(not(target_arch = "x86_64"))]
fn bench_kernels(_audio: &[f32], _repeats: usize) -> Vec<(&'static str, f64)> {
	Vec::new()
}

fn main() {
	let args: Vec<String> = std::env::args().collect();
	let path = args.get(1).expect("usage: earshot2_reference <wav> [--bench N]");
	let repeats: usize = match args.get(2).map(String::as_str) {
		Some("--bench") => args.get(3).and_then(|v| v.parse().ok()).unwrap_or(10),
		_ => 0
	};
	let audio = read_wav(path);

	let mut exact = exact_detector();
	let scores: Vec<u16> = audio.chunks_exact(FRAME_SIZE).map(|frame| exact.predict(frame).as_q15()).collect();
	let mut default = Detector::default();
	let default_scores: Vec<u16> = audio.chunks_exact(FRAME_SIZE).map(|frame| default.predict(frame).as_q15()).collect();
	let segs: Vec<String> = segments_with_detector(audio.as_slice(), exact_detector(), &SegmenterOptions::default())
		.map(|s| format!("[{},{}]", s.start_sample(), s.end_sample()))
		.collect();

	// The fastest upstream path: the run-time selected SIMD detector, frame by frame.
	let bench_ms = bench(&audio, repeats, Detector::default);
	let kernels: Vec<String> = if repeats == 0 {
		Vec::new()
	} else {
		bench_kernels(&audio, repeats).iter().map(|(name, ms)| format!("\"{name}\":{ms:.6}")).collect()
	};

	println!(
		"{{\"sample_rate\":16000,\"frame_size\":{},\"num_samples\":{},\"scores_q15\":[{}],\"default_q15\":[{}],\"segments\":[{}],\"bench_ms\":{:.6},\"bench_kernels_ms\":{{{}}}}}",
		FRAME_SIZE,
		audio.len(),
		join(scores.iter()),
		join(default_scores.iter()),
		segs.join(","),
		bench_ms,
		kernels.join(",")
	);
}