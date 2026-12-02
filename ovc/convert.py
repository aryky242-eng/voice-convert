"""Minimal OpenVoice V2 tone-color converter (no watermark, no TTS parts). MIT licensed upstream: myshell-ai/OpenVoice."""
import numpy as np
import torch
import librosa
import soundfile as sf
from huggingface_hub import hf_hub_download
from ovc import utils
from ovc.mel_processing import spectrogram_torch
from ovc.models import SynthesizerTrn

REPO = "myshell-ai/OpenVoiceV2"


class Converter:
    def __init__(self):
        cfg = hf_hub_download(REPO, "converter/config.json")
        ckpt = hf_hub_download(REPO, "converter/checkpoint.pth")
        self.hps = utils.get_hparams_from_file(cfg)
        h = self.hps
        self.model = SynthesizerTrn(
            len(getattr(h, "symbols", [])), h.data.filter_length // 2 + 1,
            n_speakers=h.data.n_speakers, **h.model).eval()
        d = torch.load(ckpt, map_location="cpu")
        self.model.load_state_dict(d["model"], strict=False)
        del d

    def _spec(self, audio):
        h = self.hps.data
        y = torch.FloatTensor(audio).unsqueeze(0)
        return spectrogram_torch(y, h.filter_length, h.sampling_rate, h.hop_length, h.win_length, center=False)

    def _load(self, path, max_sec):
        a, _ = librosa.load(path, sr=self.hps.data.sampling_rate, duration=max_sec)
        return a

    @torch.no_grad()
    def embed(self, path, max_sec=60):
        g = self.model.ref_enc(self._spec(self._load(path, max_sec)).transpose(1, 2)).unsqueeze(-1)
        return g

    @torch.no_grad()
    def convert(self, src_path, tgt_path, out_path, tau=0.3, chunk_sec=3, max_sec=120):
        sr = self.hps.data.sampling_rate
        tgt_se = self.embed(tgt_path, 30)
        audio = self._load(src_path, max_sec)
        src_se = self.embed(src_path, 60)
        out, step = [], chunk_sec * sr
        for i in range(0, len(audio), step):
            part = audio[i:i + step]
            if len(part) < 2048:
                continue
            spec = self._spec(part)
            lens = torch.LongTensor([spec.size(-1)])
            o = self.model.voice_conversion(spec, lens, sid_src=src_se, sid_tgt=tgt_se, tau=tau)[0][0, 0]
            out.append(o.cpu().float().numpy())
        sf.write(out_path, np.concatenate(out), sr)
        return out_path
