"""Reference values for the Rust tests, from SpeechBrain. Uses a synthetic signal, not anyone's voice."""
from pathlib import Path
import numpy as np, torch
from speechbrain.inference.speaker import EncoderClassifier
from speechbrain.utils.fetching import LocalStrategy

root = Path(__file__).resolve().parents[1]
m = (root / "models/ecapa").as_posix()  # local copy of speechbrain/spkrec-ecapa-voxceleb
enc = EncoderClassifier.from_hparams(m, savedir=m, local_strategy=LocalStrategy.NO_LINK, overrides={"pretrained_path": m})
t = np.arange(24000) / 16000
f0 = 140 + 25 * np.sin(2 * np.pi * 1.3 * t)
ph = 2 * np.pi * np.cumsum(f0) / 16000
x = sum(np.sin(k * ph) / k * (1 + 0.8 * np.sin(2 * np.pi * (2 + k % 3) * t)) for k in range(1, 30))
x = 0.1 * x * (np.sin(2 * np.pi * 3 * t) > -0.6) + 0.002 * np.random.default_rng(0).standard_normal(24000)
w = torch.from_numpy(x.astype("f4"))[None]
with torch.no_grad():
    f = enc.mods.mean_var_norm(enc.mods.compute_features(w), torch.ones(1))
    e = enc.encode_batch(w)
out = root / "tests/data"
out.mkdir(parents=True, exist_ok=True)
for name, v in {"clip16k": w, "feats": f, "emb": e}.items():
    v.numpy().astype("<f4").tofile(out / f"{name}.f32")
