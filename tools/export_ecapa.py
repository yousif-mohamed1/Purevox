"""Export the ECAPA speaker model to models/ecapa.onnx (weights stored as float16).
Input: (1, 151, 80) mean-normalised log-mel features = 1.5 s. Output: (1, 192)."""
import sys
from pathlib import Path
import numpy as np, onnx, torch
from onnx import TensorProto, helper, numpy_helper
from speechbrain.inference.speaker import EncoderClassifier
from speechbrain.utils.fetching import LocalStrategy

root = Path(__file__).resolve().parents[1]
m = (root / "models/ecapa").as_posix()  # local copy of speechbrain/spkrec-ecapa-voxceleb
enc = EncoderClassifier.from_hparams(m, savedir=m, local_strategy=LocalStrategy.NO_LINK, overrides={"pretrained_path": m})


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = enc.mods.embedding_model

    def forward(self, x):
        return self.net(x)[:, 0]


out = root / "models/ecapa.onnx"
torch.onnx.export(Net().eval(), torch.randn(1, 151, 80), str(out), opset_version=13,
                  input_names=["feats"], output_names=["emb"], dynamo=False)
g = onnx.load(out)
casts, inits = [], []
for t in g.graph.initializer:
    a = numpy_helper.to_array(t)
    if a.dtype == np.float32 and a.size > 1000:
        inits.append(numpy_helper.from_array(a.astype(np.float16), t.name + "_f16"))
        casts.append(helper.make_node("Cast", [t.name + "_f16"], [t.name], to=TensorProto.FLOAT))
    else:
        inits.append(t)
nodes = casts + list(g.graph.node)
del g.graph.initializer[:], g.graph.node[:]
g.graph.initializer.extend(inits); g.graph.node.extend(nodes)
# Fixed output size and no leftover symbolic shapes: the Rust runtime needs both.
del g.graph.value_info[:]
for d, n in zip(g.graph.output[0].type.tensor_type.shape.dim, (1, 192)):
    d.Clear(); d.dim_value = n
onnx.checker.check_model(g); onnx.save(g, out)
print("MB", out.stat().st_size / 1e6, sorted({n.op_type for n in nodes}))
