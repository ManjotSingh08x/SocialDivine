"""Offline control-flow test using tiny stand-in backbones; no pretrained weights downloaded."""
from pathlib import Path
from types import SimpleNamespace, ModuleType
import io
import sys
import torch
from torch import nn

# Replace only the external model factory inside this test process.
class TinyBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(12, 12)
        self.v_proj = nn.Linear(12, 12)
    def forward(self, x):
        return torch.tanh(self.q_proj(x)) * self.v_proj(x)

class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(num_hidden_layers=3, hidden_size=12)
        self.embeddings = nn.Linear(3, 12)
        self.layer = nn.ModuleList([TinyBlock() for _ in range(3)])
        self.norm = nn.LayerNorm(12)
    def gradient_checkpointing_enable(self, **kwargs):
        pass
    def forward(self, pixel_values):
        x = self.embeddings(pixel_values.mean(dim=(-2,-1)))
        for block in self.layer:
            x = x + block(x)
        return SimpleNamespace(pooler_output=self.norm(x))

def pretrained(*args, **kwargs):
    with torch.random.fork_rng():
        torch.manual_seed(123)
        return TinyBackbone()

stub = ModuleType("transformers")
stub.AutoModel = SimpleNamespace(from_pretrained=pretrained)
sys.modules["transformers"] = stub
from model import CrossModalDINO, LoRALinear, build_param_groups, symmetric_info_nce
from dataset import load_config, build_pair_list, split_pairs, flight_key
from train import recall_at_k, evaluate

def main():
    config = load_config(Path(__file__).with_name("config.yaml"))
    pairs = build_pair_list(config["data"]["root"], "rgb", "thermal_png16")
    train, val = split_pairs(pairs, .1, 42, "flight")
    assert len(pairs)==1465
    assert not ({flight_key(p) for p in train} & {flight_key(p) for p in val})
    model_cfg = dict(config["model"], head_hidden_dim=16, embed_dim=8)
    model = CrossModalDINO(model_cfg)
    assert len(model.lora_modules) == 6
    assert sum(isinstance(m, TinyBackbone) for m in model.modules()) == 1
    assert all("lora_" in n for n, p in model.backbone.named_parameters() if p.requires_grad)
    rgb = torch.randn(4,3,16,16)
    thermal = torch.randn(4,3,16,16)
    model.eval()
    torch.testing.assert_close(model.encode_rgb(rgb), model.encode_thermal(rgb))
    torch.testing.assert_close(model.backbone_features(rgb, "rgb"), pretrained()(rgb).pooler_output)
    for modality, images in (("rgb", rgb), ("thermal", thermal)):
        model.zero_grad(set_to_none=True)
        getattr(model, f"encode_{modality}")(images)[:, 0].sum().backward()
        assert model.backbone.layer[0].q_proj.lora_B.grad.abs().sum() > 0
    model.zero_grad(set_to_none=True)
    model.train()
    optimizer = torch.optim.AdamW(build_param_groups(model, config["train"]))
    before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
    a,b = model(rgb,thermal)
    loss=symmetric_info_nce(a,b,model.temperature_scale())
    assert torch.isfinite(loss)
    loss.backward()
    for module in model.backbone.modules():
        if isinstance(module, LoRALinear):
            assert module.lora_B.grad.abs().sum() > 0
            assert module.base.weight.grad is None
    optimizer.step()
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            assert parameter.grad is None
            assert torch.equal(parameter, before[name])
    assert not torch.equal(model.backbone.layer[0].q_proj.lora_B, before["backbone.layer.0.q_proj.lora_B"])
    buffer=io.BytesIO()
    torch.save(model.trainable_state_dict(), buffer)
    buffer.seek(0)
    restored=CrossModalDINO(model_cfg)
    restored.load_trainable_state_dict(torch.load(buffer,weights_only=True))
    model.eval();restored.eval()
    for x,y in zip(model(rgb,thermal),restored(rgb,thermal)):
        torch.testing.assert_close(x,y)
    delta = model.trainable_state_dict()
    assert all("lora_" in k or k.startswith("head.") or k == "logit_scale" for k in delta)
    try:
        restored.load_trainable_state_dict(dict(delta, unrelated=torch.tensor(0.)))
    except RuntimeError:
        pass
    else:
        raise AssertionError("Invalid checkpoint must fail")
    aligned=torch.eye(4)
    assert symmetric_info_nce(aligned,aligned,torch.tensor(10.)) < symmetric_info_nce(aligned,aligned.roll(1,0),torch.tensor(10.))
    assert recall_at_k(torch.zeros(4,4))[1] == 25.
    assert recall_at_k(torch.eye(4))[1] == 100.
    for heads in (True,False):
        result=evaluate(model,[(rgb,thermal)],torch.device("cpu"),None,use_heads=heads)
        assert 0 <= result["mean_R@1"] <= 100
    for invalid in (dict(model_cfg["lora"], rank=0), dict(model_cfg["lora"], target_modules=["missing"])):
        try:
            CrossModalDINO(dict(model_cfg, lora=invalid))
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid LoRA config must fail")
    # Exercise the real training loop, including baseline, max-steps and saved checkpoints.
    import copy
    import train as trainer
    smoke = copy.deepcopy(config)
    smoke["model"] = dict(model_cfg, model_id="offline-tiny-stand-in")
    smoke["data"]["num_workers"] = 0
    smoke["train"].update(epochs=1, batch_size=4, log_every=1,
                          output_dir=str(Path(__file__).parent / "runs" / "_offline_test"))
    original_loader, original_split, original_argv = trainer.load_config, trainer.split_pairs, sys.argv[:]
    trainer.load_config = lambda *args: copy.deepcopy(smoke)
    trainer.split_pairs = lambda *args: (train[:8], val[:8])
    sys.argv = ["train.py", "--max-steps", "2"]
    try:
        trainer.main()
    finally:
        trainer.load_config, trainer.split_pairs, sys.argv = original_loader, original_split, original_argv
    runs = sorted(Path(smoke["train"]["output_dir"]).iterdir())
    latest = runs[-1]
    checkpoint = torch.load(latest / "last.pt", weights_only=True)
    assert checkpoint["epoch"] == 1
    restored.load_trainable_state_dict(checkpoint["model"])
    assert len((latest / "train_log.csv").read_text().splitlines()) == 3
    assert (latest / "best.pt").is_file()
    print("PASS: real training loop on 8 real image pairs with tiny backbones; 2 updates, logs and checkpoints")
    print(f"PASS: {len(pairs)} real pairs; {len(train)}/{len(val)} disjoint flight split")
    print("PASS: single shared encoder; both modalities backpropagate to LoRA; frozen weights unchanged")
    print("PASS: optimizer groups, InfoNCE, checkpoint round-trip, retrieval ties, baseline/head evaluation")
    print("LIMIT: tiny stand-in backbones; actual pretrained ViT-L/CUDA execution must be checked remotely")
if __name__=="__main__": main()
