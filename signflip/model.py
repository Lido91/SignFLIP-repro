"""SignFLIP reproduction model (paper: Findings of EMNLP 2026, pp. 17562-17576).

Tags used in comments:
  [PAPER]   stated in the paper (section / equation / table given)
  [ASSUME]  not stated; engineering choice, listed in REPRODUCTION.md

Dimension symbols: B batch, T frames, V joints of one part (9/21/21/18),
C=256 GCN channels, D=768 mT5 hidden size, U text tokens.
"""
import math
import os

import torch
import torch.nn.functional as F
from torch import nn
from transformers import MT5ForConditionalGeneration, T5Tokenizer

from .data import PART_ORDER, PART_JOINTS
from .dist import concat_all_gather, get_rank
from .stgcn_layers import Graph
from .stgcn_layers.stgcn_block import STGCNChain

# local mT5-Base weights; override with SIGNFLIP_MT5 or the config key mt5_path
MT5_PATH = os.environ.get("SIGNFLIP_MT5", "/home/student/hwu/Workplace/Uni-Sign/pretrained_weight/mt5-base")

# left and right hand share weights (as in Uni-Sign)
PART_KEY = {"body": "body", "left": "hand", "right": "hand", "face_all": "face_all"}
GRAPH_LAYOUT = {"body": "body", "hand": "right", "face_all": "face_all"}


def _adjacency(key):
    graph = Graph(layout=GRAPH_LAYOUT[key], strategy="distance", max_hop=1)
    return torch.tensor(graph.A, dtype=torch.float32)


class PoseEncoder(nn.Module):
    """parts [B,T,V,3] -> per-frame features [B,T,D].

    [PAPER] Sec. 3.1/3.2: three-layer spatial GCN per keypoint group, output
    projected to the mT5 hidden size.
    [ASSUME] the temporal ST-GCN chain, joint mean-pooling, part concatenation
    and body-anchor addition are taken from Uni-Sign; the paper describes no
    temporal operator, but masked-frame reconstruction (Eq. 1) needs one.
    """

    def __init__(self, d_model, channels=256, temporal_layers=3, temporal_kernel=5,
                 joint_embedding=False):
        super().__init__()
        # [ASSUME] optional learnable joint-identity embedding. The GCN weights
        # are shared by all joints and the five finger chains are symmetric in
        # the hand graph, so without it the pooled feature cannot tell fingers apart.
        self.joint_emb = nn.ParameterDict()
        self.proj_linear = nn.ModuleDict()
        self.spatial = nn.ModuleDict()
        self.temporal = nn.ModuleDict()
        self.mask_token = nn.ParameterDict()
        for key in ("body", "hand", "face_all"):
            A = _adjacency(key)
            k = A.size(0)
            self.proj_linear[key] = nn.Linear(3, 64)
            self.spatial[key] = STGCNChain(64, [[64, 1], [128, 1], [channels, 1]], (1, k), A, True)
            self.temporal[key] = (
                STGCNChain(channels, [[channels, temporal_layers]], (temporal_kernel, k), A, True)
                if temporal_layers > 0 else nn.Identity()
            )
            # [PAPER] Sec. 3.2 learnable mask token; [ASSUME] applied in the
            # 64-d joint embedding space, one token per keypoint group
            self.mask_token[key] = nn.Parameter(torch.zeros(64))
            nn.init.trunc_normal_(self.mask_token[key], std=0.02)
            if joint_embedding:
                self.joint_emb[key] = nn.Parameter(torch.zeros(A.size(-1), 64))
                nn.init.trunc_normal_(self.joint_emb[key], std=0.02)
        self.part_para = nn.Parameter(torch.zeros(channels * len(PART_ORDER)))
        self.pose_proj = nn.Linear(channels * len(PART_ORDER), d_model)

    def forward(self, parts, frame_mask=None):
        feats, body_feat = [], None
        for part in PART_ORDER:
            key = PART_KEY[part]
            h = self.proj_linear[key](parts[part])                  # B,T,V,64
            if frame_mask is not None:
                h = torch.where(frame_mask[:, :, None, None], self.mask_token[key].to(h.dtype), h)
            if key in self.joint_emb:
                h = h + self.joint_emb[key].to(h.dtype)
            g = self.spatial[key](h.permute(0, 3, 1, 2))            # B,C,T,V
            if part == "body":
                body_feat = g
            elif part == "left":
                g = g + body_feat[..., -2:-1].detach()
            elif part == "right":
                g = g + body_feat[..., -1:].detach()
            else:
                g = g + body_feat[..., 0:1].detach()
            g = self.temporal[key](g)
            feats.append(g.mean(-1).transpose(1, 2))                # B,T,C
        return self.pose_proj(torch.cat(feats, dim=-1) + self.part_para)  # B,T,D


class PoseDecoder(nn.Module):
    """per-frame features [B,T,D] -> parts, each [B,T,V,2].

    [PAPER] Sec. 3.1/3.2: mirrors the pose encoder (three-layer spatial GCN).
    [ASSUME] un-pooling (the mirror of the encoder's joint mean-pooling),
    mirrored temporal chain, final Linear(64 -> 2).
    unpool='joint_linear': one linear map per joint (default);
    unpool='broadcast': the frame feature copied to every joint plus a joint
    embedding (learns much more slowly, kept for comparison).
    """

    def __init__(self, d_model, channels=256, temporal_layers=3, temporal_kernel=5,
                 unpool="joint_linear", out_scale=None):
        super().__init__()
        # the last linear layer works in "coordinate x out_scale" units
        self.out_scale = dict(out_scale or {})
        self.channels = channels
        self.unpool_mode = unpool
        self.unpool = nn.ModuleDict()
        self.feat_proj = nn.Linear(d_model, channels * len(PART_ORDER))
        self.joint_emb = nn.ParameterDict()
        self.temporal = nn.ModuleDict()
        self.spatial = nn.ModuleDict()
        self.out_linear = nn.ModuleDict()
        for key in ("body", "hand", "face_all"):
            A = _adjacency(key)
            k = A.size(0)
            self.joint_emb[key] = nn.Parameter(torch.zeros(A.size(-1), channels))
            nn.init.trunc_normal_(self.joint_emb[key], std=0.02)
            if unpool == "joint_linear":
                self.unpool[key] = nn.Linear(channels, A.size(-1) * channels)
            self.temporal[key] = (
                STGCNChain(channels, [[channels, temporal_layers]], (temporal_kernel, k), A, True)
                if temporal_layers > 0 else nn.Identity()
            )
            self.spatial[key] = STGCNChain(channels, [[128, 1], [64, 1], [64, 1]], (1, k), A, True)
            self.out_linear[key] = nn.Linear(64, 2)

    def forward(self, feats):
        chunks = self.feat_proj(feats).split(self.channels, dim=-1)
        out = {}
        for part, chunk in zip(PART_ORDER, chunks):
            key = PART_KEY[part]
            if self.unpool_mode == "joint_linear":
                B, T, _ = chunk.shape
                h = self.unpool[key](chunk).view(B, T, -1, self.channels) + self.joint_emb[key]
                h = h.permute(0, 3, 1, 2)                           # B,C,T,V
            else:
                h = chunk.transpose(1, 2)[..., None] + self.joint_emb[key].t()[None, :, None, :]
            h = self.spatial[key](self.temporal[key](h))            # B,64,T,V
            out[part] = self.out_linear[key](h.permute(0, 2, 3, 1)) / self.out_scale.get(part, 1.0)  # B,T,V,2
        return out


def _sinusoid(length, dim):
    pe = torch.zeros(length, dim)
    pos = torch.arange(length, dtype=torch.float)[:, None]
    div = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim))
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class NARGenerator(nn.Module):
    """Text features [B,U,D] -> pose features [B,T,D] in one pass.

    [PAPER] Sec. 3.1/3.3: MLP length predictor on the text features, learnable
    initial tokens, cross-attention to the text features, non-autoregressive.
    [ASSUME] depth/width/heads, log-length regression, query table size, and
    that the length head reads detached text features (so the undocumented
    length loss cannot change the gradients of Eq. 8).
    """

    def __init__(self, d_model, layers=4, heads=8, ff=2048, dropout=0.1, max_len=256):
        super().__init__()
        self.max_len = max_len
        self.queries = nn.Parameter(torch.zeros(max_len, d_model))
        nn.init.trunc_normal_(self.queries, std=0.02)
        self.register_buffer("pos", _sinusoid(max_len, d_model), persistent=False)
        layer = nn.TransformerDecoderLayer(d_model, heads, ff, dropout, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, layers)
        self.out_norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.length_head = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 1))
        # start near the log of a typical clip length so early steps are sane
        nn.init.constant_(self.length_head[-1].bias, math.log(100.0))

    def predict_log_length(self, text_feat, text_mask):
        w = text_mask.unsqueeze(-1).to(text_feat.dtype)
        pooled = (text_feat.detach() * w).sum(1) / w.sum(1).clamp(min=1)
        return self.length_head(pooled).squeeze(-1)

    def predict_length(self, text_feat, text_mask):
        log_len = self.predict_log_length(text_feat, text_mask)
        return log_len.exp().round().long().clamp(1, self.max_len)

    def forward(self, text_feat, text_mask, frame_valid):
        T = frame_valid.shape[1]
        q = (self.queries[:T] + self.pos[:T]).unsqueeze(0).expand(frame_valid.shape[0], -1, -1)
        h = self.decoder(q.to(text_feat.dtype), text_feat,
                         tgt_key_padding_mask=~frame_valid,
                         memory_key_padding_mask=~text_mask)
        return self.out_proj(self.out_norm(h))


def span_mask(lengths, T, window=24, n=8):
    """[PAPER] Sec. 3.2: mask n consecutive frames out of a 24-frame window.
    [ASSUME] the clip is tiled into windows, one random n-frame span each; n
    is not given in the paper."""
    B = lengths.shape[0]
    device = lengths.device
    idx = torch.arange(T, device=device)
    num_win = (T + window - 1) // window
    offsets = torch.randint(0, window - n + 1, (B, num_win), device=device)
    off = offsets[:, idx // window]
    pos = (idx % window)[None]
    mask = (pos >= off) & (pos < off + n)
    return mask & (idx[None] < lengths[:, None])


def masked_smooth_l1(pred_parts, gt_parts, frame_valid, parts=PART_ORDER, scale=None):
    """SmoothL1 (beta=1) averaged over observed coordinates of valid frames.
    scale: optional part -> factor; the loss is taken on coordinate x factor."""
    num, den = 0.0, 0.0
    for part in parts:
        gt = gt_parts[part]
        k = (scale or {}).get(part, 1.0)
        w = ((gt[..., 2] > 0) & frame_valid[:, :, None]).float()
        # float32 on purpose: the terms are ~1e-3 and summed over many joints
        loss = F.smooth_l1_loss(pred_parts[part].float() * k, gt[..., :2].float() * k, reduction="none").sum(-1)
        num = num + (loss * w).sum()
        den = den + w.sum() * 2
    return num / den.clamp(min=1)


def masked_mean(x, mask):
    w = mask.unsqueeze(-1).to(x.dtype)
    return (x * w).sum(1) / w.sum(1).clamp(min=1)


class SignFLIP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        dtype = torch.float32
        self.mt5 = MT5ForConditionalGeneration.from_pretrained(cfg.get("mt5_path", MT5_PATH), torch_dtype=dtype)
        self.tokenizer = T5Tokenizer.from_pretrained(cfg.get("mt5_path", MT5_PATH), legacy=False)
        D = self.mt5.config.d_model
        enc_kw = dict(channels=cfg.get("gcn_channels", 256),
                      temporal_layers=cfg.get("temporal_layers", 3),
                      temporal_kernel=cfg.get("temporal_kernel", 5))
        # [ASSUME] the paper gives no coordinate normalisation. With Uni-Sign's
        # normalisation hand/face coordinates are 2x/10x smaller than the body's,
        # so their share of Eq. 2 is tiny; these factors rescale them in the loss.
        hs, fs = float(cfg.get("hand_coord_scale", 1.0)), float(cfg.get("face_coord_scale", 1.0))
        self.part_scale = {"body": 1.0, "left": hs, "right": hs, "face_all": fs}
        self.pose_decoder = PoseDecoder(D, unpool=cfg.get("decoder_unpool", "joint_linear"),
                                        out_scale=self.part_scale, **enc_kw)
        enc_kw["joint_embedding"] = bool(cfg.get("encoder_joint_embedding", False))
        self.pose_encoder = PoseEncoder(D, **enc_kw)
        self.nar = NARGenerator(D, layers=cfg.get("nar_layers", 4), heads=cfg.get("nar_heads", 8),
                                ff=cfg.get("nar_ff", 2048), dropout=cfg.get("nar_dropout", 0.1),
                                max_len=cfg.get("max_length", 256))
        # frozen distillation teacher for Stage 3 (filled by load_teacher)
        self.teacher_encoder = PoseEncoder(D, **enc_kw)
        for p in self.teacher_encoder.parameters():
            p.requires_grad = False
        self.stage = None
        self._frozen = []

    # ------------------------------------------------------------ stage setup
    def configure_stage(self, stage, lr):
        """Set requires_grad and return optimizer parameter groups.

        [PAPER] Fig. 2 caption + Sec. 3.3:
          Stage 1 trains pose encoder + pose decoder (mT5 frozen).
          Stage 2 trains pose encoder + mT5 (pose decoder frozen).
          Stage 3 trains mT5 encoder, NAR transformer, pose decoder; the mT5
          encoder and pose decoder use 1 % of the NAR learning rate.
        """
        self.stage = stage
        for p in self.parameters():
            p.requires_grad = False
        groups = []

        def enable(module, scale, name):
            params = [p for p in module.parameters()]
            for p in params:
                p.requires_grad = True
            groups.append({"params": params, "lr": lr * scale, "lr_scale": scale, "name": name})

        if stage == 1:
            enable(self.pose_encoder, 1.0, "pose_encoder")
            enable(self.pose_decoder, 1.0, "pose_decoder")
            self._frozen = ["mt5", "nar", "teacher_encoder"]
        elif stage == 2:
            enable(self.pose_encoder, 1.0, "pose_encoder")
            enable(self.mt5, 1.0, "mt5")
            # the mask tokens are only used by Stage-1 masking
            for p in self.pose_encoder.mask_token.parameters():
                p.requires_grad = False
            groups[0]["params"] = [p for p in groups[0]["params"] if p.requires_grad]
            self._frozen = ["pose_decoder", "nar", "teacher_encoder"]
        elif stage == 3:
            ratio = self.cfg.get("stage3_lr_ratio", 0.01)
            enable(self.nar, 1.0, "nar")
            enable(self.mt5.encoder, ratio, "mt5_encoder")
            enable(self.pose_decoder, ratio, "pose_decoder")
            # [ASSUME] the token embedding is shared with the frozen mT5
            # decoder, so it stays frozen unless configured otherwise
            if self.cfg.get("stage3_freeze_shared_embedding", True):
                for p in self.mt5.shared.parameters():
                    p.requires_grad = False
                groups[1]["params"] = [p for p in groups[1]["params"] if p.requires_grad]
            self._frozen = ["pose_encoder", "teacher_encoder"]
        else:
            raise ValueError(stage)
        self.train(self.training)
        return groups

    def train(self, mode=True):
        super().train(mode)
        # frozen modules stay in eval mode: BatchNorm statistics and dropout
        for name in self._frozen:
            getattr(self, name).eval()
        if self.stage == 3:
            self.mt5.decoder.eval()
        return self

    def load_teacher(self, state_dict):
        """Copy pose-encoder weights from a checkpoint into the frozen teacher."""
        sub = {k[len("pose_encoder."):]: v for k, v in state_dict.items() if k.startswith("pose_encoder.")}
        if not sub:
            raise ValueError("checkpoint holds no pose_encoder.* weights")
        self.teacher_encoder.load_state_dict(sub, strict=True)

    # ------------------------------------------------------------------ text
    def encode_text(self, texts, prompt="", max_tokens=128):
        device = self.mt5.device
        tok = self.tokenizer([prompt + t for t in texts], padding="longest", truncation=True,
                             max_length=max_tokens, return_tensors="pt").to(device)
        feat = self.mt5.encoder(input_ids=tok.input_ids, attention_mask=tok.attention_mask).last_hidden_state
        return feat, tok.attention_mask.bool()

    # --------------------------------------------------------------- stage 1
    def forward_stage1(self, batch):
        cfg = self.cfg
        parts, valid, lengths = batch["parts"], batch["frame_valid"], batch["lengths"]
        fmask = span_mask(lengths, valid.shape[1], cfg.get("mpm_window", 24), cfg.get("mpm_n", 8))
        feats = self.pose_encoder(parts, fmask)                     # Eq. 1
        recon = self.pose_decoder(feats)
        loss_valid = valid & fmask if cfg.get("recon_masked_only", False) else valid
        l_recon = masked_smooth_l1(recon, parts, loss_valid, scale=self.part_scale)  # Eq. 2
        with torch.no_grad():                                       # frozen LLM anchor
            text_feat, text_mask = self.encode_text(batch["texts"])
            t = masked_mean(text_feat, text_mask)
        s = masked_mean(feats, valid)
        offset = 0
        if self.training:
            # multi-GPU: text anchors from every rank act as negatives. They
            # carry no gradient anyway (frozen mT5), so a plain all_gather is exact.
            offset = get_rank() * len(s)
            t = concat_all_gather(t)
        logits = F.normalize(s.float(), dim=-1) @ F.normalize(t.float(), dim=-1).t()
        logits = logits / cfg.get("temperature", 0.07)
        target = torch.arange(len(s), device=s.device) + offset
        l_align = F.cross_entropy(logits, target)                   # Eq. 3 (sign -> text)
        loss = l_recon + cfg.get("alpha", 0.05) * l_align           # Eq. 4
        acc = (logits.argmax(-1) == target).float().mean()
        return {"loss": loss, "recon": l_recon.detach(), "align": l_align.detach(),
                "align_acc": acc.detach(), "mask_ratio": fmask.float().sum() / valid.float().sum()}

    # --------------------------------------------------------------- stage 2
    def _slt_inputs(self, batch):
        feats = self.pose_encoder(batch["parts"])
        prompt = self.cfg.get("slt_prompt", "Generate sentence for the feature: ")
        tok = self.tokenizer([prompt] * len(batch["texts"]), padding="longest",
                             return_tensors="pt").to(feats.device)
        prefix = self.mt5.encoder.embed_tokens(tok.input_ids)
        embeds = torch.cat([prefix, feats.to(prefix.dtype)], dim=1)
        mask = torch.cat([tok.attention_mask, batch["frame_valid"].long()], dim=1)
        return embeds, mask

    def forward_stage2(self, batch):
        embeds, mask = self._slt_inputs(batch)
        tgt = self.tokenizer(batch["texts"], return_tensors="pt", padding=True, truncation=True,
                             max_length=self.cfg.get("max_target_tokens", 50))
        labels = tgt.input_ids.to(embeds.device)
        labels[labels == self.tokenizer.pad_token_id] = -100
        out = self.mt5(inputs_embeds=embeds, attention_mask=mask, labels=labels)
        logits = out.logits.float()
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1),
                               ignore_index=-100,
                               label_smoothing=self.cfg.get("label_smoothing", 0.0))  # Eq. 5
        return {"loss": loss}

    @torch.no_grad()
    def translate(self, batch, num_beams=4, max_new_tokens=100):
        embeds, mask = self._slt_inputs(batch)
        ids = self.mt5.generate(inputs_embeds=embeds, attention_mask=mask,
                                num_beams=num_beams, max_new_tokens=max_new_tokens)
        return self.tokenizer.batch_decode(ids, skip_special_tokens=True)

    # --------------------------------------------------------------- stage 3
    def _slg_text(self, texts, langs):
        prompt = self.cfg.get("slg_prompt", "Generate sign language pose for the sentence: ")
        return self.encode_text(texts, prompt)

    def forward_stage3(self, batch):
        cfg = self.cfg
        parts, valid, lengths = batch["parts"], batch["frame_valid"], batch["lengths"]
        text_feat, text_mask = self._slg_text(batch["texts"], batch["langs"])
        f_hat = self.nar(text_feat, text_mask, valid)               # ground-truth length in training
        pose_hat = self.pose_decoder(f_hat)
        with torch.no_grad():
            f_ref = self.teacher_encoder(parts)                     # frozen teacher, no gradient
        l_recon = masked_smooth_l1(pose_hat, parts, valid, scale=self.part_scale)
        w = valid.to(f_hat.dtype)
        cos = 1 - F.cosine_similarity(f_hat.float(), f_ref.float(), dim=-1)
        mse = (f_hat.float() - f_ref.float()).pow(2).mean(-1)
        l_distill = ((cos + mse) * w).sum() / w.sum().clamp(min=1)  # Eq. 6
        # Eq. 7: hands are already expressed relative to the hand root
        l_hand = masked_smooth_l1(pose_hat, parts, valid, parts=("left", "right"), scale=self.part_scale)
        l_len = F.smooth_l1_loss(self.nar.predict_log_length(text_feat, text_mask),
                                 lengths.float().log())
        loss = (l_recon + cfg.get("beta", 1.0) * l_distill + cfg.get("gamma", 0.5) * l_hand  # Eq. 8
                + cfg.get("length_weight", 1.0) * l_len)
        return {"loss": loss, "recon": l_recon.detach(), "distill": l_distill.detach(),
                "hand": l_hand.detach(), "len": l_len.detach()}

    @torch.no_grad()
    def generate_pose(self, texts, langs=None, lengths=None):
        """Text -> pose parts with conf=1. lengths=None uses the length head;
        passing lengths is the ground-truth-length oracle (must be reported)."""
        text_feat, text_mask = self._slg_text(texts, langs)
        if lengths is None:
            lengths = self.nar.predict_length(text_feat, text_mask)
        lengths = lengths.clamp(1, self.nar.max_len)
        T = int(lengths.max())
        valid = torch.arange(T, device=lengths.device)[None] < lengths[:, None]
        pose = self.pose_decoder(self.nar(text_feat, text_mask, valid))
        parts = {}
        for part in PART_ORDER:
            xy = pose[part].float().clamp(-1, 1)
            full = torch.cat([xy, torch.ones_like(xy[..., :1])], dim=-1)
            parts[part] = full * valid[:, :, None, None]
        return {"parts": parts, "frame_valid": valid, "lengths": lengths, "texts": list(texts)}

    def forward(self, batch):
        return getattr(self, f"forward_stage{self.stage}")(batch)


def checkpoint_state(model, stage):
    """Stage 1 never changes mT5, so its 2.3 GB of weights are not stored."""
    state = model.state_dict()
    skip = ()
    if stage == 1:
        skip += ("mt5.",)
    if stage != 3:
        skip += ("teacher_encoder.",)  # only meaningful once Stage 3 loads it
    return {k: v for k, v in state.items() if not k.startswith(skip)}


# settings that change how stored weights are interpreted; a later stage must
# use the same values as the checkpoint it starts from
ARCH_DEFAULTS = {"gcn_channels": 256, "temporal_layers": 3, "temporal_kernel": 5,
                 "decoder_unpool": "joint_linear", "hand_coord_scale": 1.0,
                 "face_coord_scale": 1.0, "encoder_joint_embedding": False, "max_length": 256}


def arch_mismatch(cfg, ckpt_cfg):
    return {k: {"now": cfg.get(k, d), "checkpoint": ckpt_cfg.get(k, d)}
            for k, d in ARCH_DEFAULTS.items() if cfg.get(k, d) != ckpt_cfg.get(k, d)}


def load_checkpoint(model, path, exclude=()):
    ckpt = torch.load(path, map_location="cpu")
    # checkpoints written by train.py always carry their config
    diff = arch_mismatch(model.cfg, ckpt["cfg"]) if "cfg" in ckpt else {}
    if diff:
        raise ValueError(f"{path} was trained with different model settings: {diff}")
    state = {k: v for k, v in ckpt["model"].items() if not k.startswith(tuple(exclude))}
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing_groups = sorted({k.split(".")[0] for k in missing})
    return ckpt, {"missing_groups": missing_groups, "unexpected": list(unexpected),
                  "loaded": len(state)}
