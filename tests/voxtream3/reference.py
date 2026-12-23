"""Generate VoXtream3 component fixtures using the upstream implementations."""

import argparse
import importlib.util
import json
from pathlib import Path
import sys
import time


def codec(args):
    import soundfile as sf
    import torch
    import torchaudio
    from moshi.models import loaders
    from safetensors.torch import load_file

    torch.set_num_threads(8)
    mimi = loaders.get_mimi(args.mimi, device="cpu", num_codebooks=32)
    audio, rate = sf.read(args.audio, dtype="float32", always_2d=True)
    audio = torch.from_numpy(audio.mean(axis=1)).reshape(1, 1, -1)
    audio = torchaudio.functional.resample(audio, rate, 24000)[..., :24000 * 3]
    with torch.inference_mode():
        codes = mimi.encode(audio)[..., :12]
        acoustic = mimi.quantizer.rvq_rest.vq.decode(codes[:, 1:].transpose(0, 1))
        checkpoint = load_file(args.checkpoint)
        scale = (mimi.quantizer.rvq_rest.vq.layers[0]._codebook.embedding.float().norm()
                 / checkpoint["mog_codebooks"][0].float().norm())
        outputs = []
        with mimi.streaming(1):
            for frame in range(codes.shape[-1]):
                semantic = mimi.quantizer.rvq_first.decode(codes[:, :1, frame:frame + 1])
                latent = acoustic[..., frame:frame + 1]
                emb = semantic + mimi.quantizer.rvq_rest.output_proj(latent)
                emb = mimi._to_encoder_framerate(emb)
                emb, = mimi.decoder_transformer(emb)
                outputs.append(mimi.decoder(emb).float())
        pcm = torch.cat(outputs, dim=-1).flatten()
    args.output.mkdir(parents=True, exist_ok=True)
    codes[0, 0].int().numpy().tofile(args.output / "semantic.i32")
    (acoustic / scale).squeeze(0).T.contiguous().numpy().tofile(args.output / "acoustic.f32")
    pcm.numpy().tofile(args.output / "expected.f32")
    sf.write(args.output / "upstream.wav", pcm.numpy(), 24000, subtype="PCM_16")
    print(f"frames={codes.shape[-1]} samples={pcm.numel()} scale={scale.item()}")


def frontend(args):
    sys.path.insert(0, str(args.upstream.resolve()))
    from voxtream.config import SpeechGeneratorConfig
    from voxtream.utils.dataset.phoneme_vocab import PhonemeVocab
    from voxtream.utils.generator.text import LanguageFrontends, text_to_phone_tokens
    from voxtream.utils.text.phonemizer import ESpeak
    config = SpeechGeneratorConfig(**json.loads((args.upstream / 'configs/generator.json').read_text()))
    vocab = PhonemeVocab.load(args.model_dir / 'phoneme_vocab.json')
    phonemizer = ESpeak('en-us')
    frontends = LanguageFrontends()
    records = []
    for language, text in [
        ("cmn", "你好，今天的天气很好。"),
        ("cmn", "我们去银行，然后去学校。"),
        ("ja", "こんにちは、東京です。"),
        ("ja", "今日はいい天気ですね。"),
        ("en", "The old library stood beside the river."),
        ("en", "Please bring three notebooks, two pencils, and a map."),
        ("en", "We walked home through the park. Did you see the birds?"),
        ("en", "I paid $12.50 for the tickets on Friday."),
        ("en", "The train leaves at 9:30 in the morning."),
        ("fr", "Bonjour, nous allons visiter la bibliothèque près de la rivière."),
        ("es", "Buenos días, vamos a visitar la biblioteca junto al río."),
        ("de", "Guten Morgen, heute gehen wir gemeinsam durch den Garten."),
        ("es", "¿Cuándo sale el tren? Compré 24 billetes para el sábado."),
        ("it", "Prima di partire, abbiamo visitato la biblioteca vicino al fiume."),
        ("it", "L'autobus arriva alle 18:30, davanti alla stazione."),
        ("tr", "Bugün arkadaşlarımızla müzeye gidiyoruz, sen de gelir misin?"),
        ("tr", "İstanbul'da 2026 yılında yeni bir okul açılacak."),
        ("de", "Am 3. Mai fahren wir mit 24 Kindern nach Berlin."),
        ("nl", "We gaan vandaag naar het museum, ga je mee?"),
        ("nl", "Op de 3. verdieping staan 25 stoelen."),
        ("hu", "Holnap délután együtt megyünk a könyvtárba."),
        ("hu", "A 2. emeleten 35 tanuló vár minket."),
        ("hi", "आज हम अपने दोस्तों के साथ संग्रहालय जा रहे हैं।"),
        ("hi", "मेरे पास २४ किताबें हैं, क्या तुम पढ़ना चाहोगे?"),
        ("cs", "Dnes jdeme s přáteli do muzea, půjdeš také?"),
        ("cs", "V roce 2026 otevřeme novou knihovnu."),
        ("es", "La entrada cuesta 12,50 euros y abre a las 9:30."),
        ("de", "Für die nächsten 10 000 Besucher gibt es 15 Prozent Rabatt."),
        ("it", "Dov'è l'uscita? È già mezzogiorno!"),
        ("tr", "Kütüphane bugün saat 09:15'te açılıyor."),
        ("nl", "Het is vandaag 12,5 graden buiten."),
        ("cs", "Přijeli jsme v 7:45 a pak šli pěšky."),
        ("hu", "A vonat 12:45-kor indul a pályaudvarról."),
        ("hi", "सुबह ९:३० बजे ट्रेन स्टेशन से निकलेगी।"),
        ("fr", "L’été prochain, nous irons à l’hôtel près de la gare."),
        ("fr", "Le train part à 8 heures, il reste 32 places !"),
    ]:
        rows, carry, phones = text_to_phone_tokens(text, config, vocab, phonemizer,
            language=language, frontends=frontends, return_phonemes=True)
        # Supply upstream phones directly for the IPA path, keeping its rows as the oracle.
        ipa = "".join(phone + " .,?!"[int(row[3])].strip() + (" " if row[4] else "|")
                      for phone, row in zip(phones, rows)).strip()
        records.append(dict(language=language, text=ipa, ipa=True, rows=rows.tolist(), carry=carry))
        records.append(dict(language=language, text=text, rows=rows.tolist(), carry=carry))

    history = ""
    for chunk in ["We visited ", "the museum ", "after lunch ", "and walked home. "]:
        rows, carry, phones = text_to_phone_tokens(chunk, config, vocab, phonemizer,
            language="en", frontends=frontends, return_phonemes=True,
            full_streaming=True, stream_text=history)
        records.append(dict(language="en", text=chunk, rows=rows.tolist(), carry=carry, streaming=True))
        history += chunk

    for language, chunks in [
        ("es", ["Cuando salga ", "el sol ", "iremos a la playa."]),
        ("fr", ["Je voudrais ", "un billet ", "pour Paris."]),
        ("cs", ["Dnes jdeme ", "s přáteli ", "do muzea."]),
    ]:
        history = ""
        for chunk in chunks:
            rows, carry, phones = text_to_phone_tokens(chunk, config, vocab, phonemizer,
                language=language, frontends=frontends, return_phonemes=True,
                full_streaming=True, stream_text=history)
            records.append(dict(language=language, text=chunk, rows=rows.tolist(), carry=carry,
                                streaming=True, history=history))
            history += chunk

    args.output.write_text(json.dumps(records, ensure_ascii=False, indent=2))


def mog(args):
    import torch
    from safetensors.torch import load_file

    spec = importlib.util.spec_from_file_location("upstream_mog", args.upstream / "voxtream/utils/mog.py")
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    model = upstream.MoGHead(1024, 256, 1024, 64, 3, 4096).eval()
    weights = load_file(args.checkpoint)
    model.load_state_dict({k.removeprefix("mog_head."): v
                           for k, v in weights.items() if k.startswith("mog_head.")})
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    random = torch.Generator().manual_seed(381061)
    with torch.inference_mode():
        for cfg in (False, True):
            features = torch.randn(2 if cfg else 1, 1024, generator=random)
            expected = model.sample(features, cfg_gamma=2.0 if cfg else None)
            name = "cfg" if cfg else "plain"
            features.numpy().tofile(args.output / f"{name}.input.f32")
            expected.numpy().tofile(args.output / f"{name}.expected.f32")


def phonemes(args):
    spec = importlib.util.spec_from_file_location("upstream_phoneme_vocab",
        args.upstream / "voxtream/utils/dataset/phoneme_vocab.py")
    upstream = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = upstream
    spec.loader.exec_module(upstream)
    vocab = upstream.PhonemeVocab.load(args.vocabulary)
    phones = []
    for root in vocab.roots:
        phones.extend((root, "ˈ" + root, "ˌ" + root, "ˊ" + root, root + "ː",
                       root + root, root + "ːː", root + "ʲ", root + "ʰ",
                       root + "̃", root + "̥̝"))
        phones.extend(root + tone for tone in vocab.tones)
    phones.extend(("t͡s", "t͡ʃ", "ε", "g", "ʰ", "ˈ", "ː", "", " ", "not-a-phone"))
    args.output.write_text(json.dumps([{"phone": ph, "row": vocab.row(ph)} for ph in phones],
                                     ensure_ascii=False))


def speaker(args):
    import soundfile as sf
    import torch
    import torchaudio

    sys.path.insert(0, str(args.upstream.resolve()))
    from redimnet2.redimnet2 import ReDimNet2Wrap
    torch.set_num_threads(8)
    checkpoint = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    model = ReDimNet2Wrap(**checkpoint["model_config"]).eval()
    model.load_state_dict(checkpoint["state_dict"])
    audio, rate = sf.read(args.audio, dtype="float32", always_2d=True)
    audio = torch.from_numpy(audio.mean(axis=1)).unsqueeze(0)
    audio = torchaudio.functional.resample(audio, rate, 16000)[..., :48000]
    with torch.inference_mode():
        embedding = model(audio)
        embedding = embedding / embedding.norm(keepdim=True)
    args.output.mkdir(parents=True, exist_ok=True)
    sf.write(args.output / "reference.wav", audio.squeeze().numpy(), 16000, subtype="FLOAT")
    embedding.numpy().tofile(args.output / "expected.f32")


def transformer(args):
    import torch
    from safetensors.torch import load_file
    from torchtune.models.llama3_2 import llama3_2

    torch.set_num_threads(8)
    model = llama3_2(vocab_size=1, num_layers=2, num_heads=8, num_kv_heads=2,
                    embed_dim=1024, max_seq_len=8, intermediate_dim=4096).eval()
    model.tok_embeddings = torch.nn.Identity()
    model.output = torch.nn.Identity()
    weights = load_file(args.checkpoint)
    model.load_state_dict({k.removeprefix("dep_former."): v
                           for k, v in weights.items() if k.startswith("dep_former.")})
    features = torch.randn(2, 4, 1024, generator=torch.Generator().manual_seed(981166))
    mask = torch.ones(4, 4, dtype=torch.bool).tril().unsqueeze(0).expand(2, -1, -1)
    with torch.inference_mode():
        expected = model(features, mask=mask, input_pos=torch.arange(4).expand(2, -1))
    args.output.mkdir(parents=True, exist_ok=True)
    features.numpy().tofile(args.output / "input.f32")
    expected.numpy().tofile(args.output / "expected.f32")


def main():
    generators = {
        "codec": (codec, ('mimi', 'checkpoint', 'audio')),
        "frontend": (frontend, ('upstream', 'model-dir')),
        "mog": (mog, ('upstream', 'checkpoint')),
        "phonemes": (phonemes, ('upstream', 'vocabulary')),
        "speaker": (speaker, ('upstream', 'checkpoint', 'audio')),
        "transformer": (transformer, ('checkpoint',)),
    }
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    for name, (generate, options) in generators.items():
        command = commands.add_parser(name)
        for option in (*options, "output"):
            command.add_argument("--" + option, type=Path, required=True)
        command.add_argument("--log", action="store_true", required=True)
        command.set_defaults(generate=generate)
    args = parser.parse_args()
    begin = time.perf_counter()
    args.generate(args)
    print(f"[TIMING] session.wall_ms {(time.perf_counter() - begin) * 1000:.6f}")


if __name__ == "__main__":
    main()
