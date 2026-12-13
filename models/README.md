# Trained weights

PyTorch state dictionaries for seed 42:

| File | Model |
|---|---|
| `lark_net_e_seed42.pt` | LARK-Net-E |
| `lark_net_lite_v2_seed42.pt` | LARK-Net-Lite |

```python
import sys; sys.path.insert(0, "src")
import torch, lark_models as lm
model = lm.LARKNet(["cnn", "hand"], n_classes=10, hand_dim=170)
model.load_state_dict(torch.load("models/lark_net_lite_v2_seed42.pt", map_location="cpu"))
model.eval()
```

For LARK-Net-E, use `["eff", "hand"]` and `pretrained=False`. Notebook 09 shows the full loading and prediction code.

Test scores of these files (macro-F1):

| Model | Chunk | Recording |
|---|:---:|:---:|
| LARK-Net-E | 0.865 | 0.874 |
| LARK-Net-Lite | 0.869 | 0.900 |

The scores were logged on a GPU with mixed precision. On a CPU, one borderline recording changes class for LARK-Net-E and its recording score becomes 0.867.
