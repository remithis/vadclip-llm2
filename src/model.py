from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from clip import clip
from utils.layers import GraphConvolution, DistanceAdj
# 引入 LLM2CLIP 相关库
from llm2vec import LLM2Vec
from transformers import AutoModel, AutoConfig, AutoTokenizer

class LayerNorm(nn.LayerNorm):

    def forward(self, x: torch.Tensor):
        orig_type = x.dtype
        ret = super().forward(x.type(torch.float32))
        return ret.type(orig_type)


class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor):
        return x * torch.sigmoid(1.702 * x)


class ResidualAttentionBlock(nn.Module):
    def __init__(self, d_model: int, n_head: int, attn_mask: torch.Tensor = None):
        super().__init__()

        self.attn = nn.MultiheadAttention(d_model, n_head)
        self.ln_1 = LayerNorm(d_model)
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(d_model, d_model * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(d_model * 4, d_model))
        ]))
        self.ln_2 = LayerNorm(d_model)
        self.attn_mask = attn_mask

    def attention(self, x: torch.Tensor, padding_mask: torch.Tensor):
        padding_mask = padding_mask.to(dtype=bool, device=x.device) if padding_mask is not None else None
        self.attn_mask = self.attn_mask.to(device=x.device) if self.attn_mask is not None else None
        return self.attn(x, x, x, need_weights=False, key_padding_mask=padding_mask, attn_mask=self.attn_mask)[0]

    def forward(self, x):
        x, padding_mask = x
        x = x + self.attention(self.ln_1(x), padding_mask)
        x = x + self.mlp(self.ln_2(x))
        return (x, padding_mask)


class Transformer(nn.Module):
    def __init__(self, width: int, layers: int, heads: int, attn_mask: torch.Tensor = None):
        super().__init__()
        self.width = width
        self.layers = layers
        self.resblocks = nn.Sequential(*[ResidualAttentionBlock(width, heads, attn_mask) for _ in range(layers)])

    def forward(self, x: torch.Tensor):
        return self.resblocks(x)



class LinearBlock(nn.Module):
    def __init__(self, dim, expansion_factor=4, dropout=0.,norm_layer=LayerNorm):
        super().__init__()
        self.fn = nn.Sequential(
            nn.Linear(dim, int(expansion_factor * dim)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(expansion_factor * dim), dim),
        )
        self.ln = norm_layer(dim)

    def forward(self, x):
        return x + self.fn(self.ln(x))
    
class TextProj(nn.Module):
    """
        LLM2CLIP 文本适配器类。
        用于将预计算的大语言模型（LLM）特征（如 4096 维）投影至 CLIP 共享空间（如 512 或 1280 维）[cite: 12, 142]。
        """
    def __init__(self, embedding_dim=4096, output_dim=1280, expansion_factor=2, num_layers_text=4, proj_bias=True, dropout=0, norm_layer=LayerNorm):
        super().__init__()
        # 记录输入的 LLM 嵌入维度（例如 Llama-3 默认是 4096）
        self.embedding_dim = embedding_dim
        # 定义文本适配器的核心架构：由多个残差线性块和一个最终投影层组成 [cite: 148, 169]
        self.adaptor = nn.Sequential(
            *[LinearBlock(embedding_dim, expansion_factor, dropout) for _ in range(num_layers_text)],
            nn.LayerNorm(embedding_dim),
            nn.Linear(embedding_dim, output_dim, bias=proj_bias),
        )
    
    def lock(self, unlocked_layers, freeze_layer_norm):
        """
                锁定（冻结）适配器的参数梯度。
                在某些实验阶段，可能需要完全冻结文本端，只更新视觉端权重 [cite: 68, 144]。
                """
        for param in self.text_adaptor.parameters():
            param.requires_grad = False

    @torch.jit.ignore
    def set_grad_checkpointing(self, enable=True):
        """
                设置梯度检查点开关，用于在训练期间以计算时间换取显存节省 [cite: 145, 421]。
                """
        self.grad_checkpointing = enable
        
    def forward(self, text, return_all_features: bool=False, l2_norm: bool=True):
        # 输入text：通常是LLM预先提取并存储的句子嵌入向量
        # 如果开启 l2_norm，则在处理前对输入特征进行 L2 归一化（对比学习的标准操作）
        if l2_norm:
            text = torch.nn.functional.normalize(text, p=2, dim=-1)
        # 将特征输入到由 LinearBlock 组成的适配器网络中
        x = self.adaptor(text)
        return x

class RefineProj(nn.Module):
    """
    专门用于 1280 -> 512 降维的二级适配器
    """
    def __init__(self, in_dim=1280, out_dim=512, num_layers=2, dropout=0.3):
        super().__init__()
        # 使用你已有的 LinearBlock 进行残差学习
        self.refine = nn.Sequential(
            *[LinearBlock(in_dim, expansion_factor=2, dropout=dropout) for _ in range(num_layers)],
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, out_dim)
        )

    def forward(self, x):
        return self.refine(x)

class CLIPVAD(nn.Module):
    def __init__(self,
                 num_class: int,
                 embed_dim: int,
                 visual_length: int,
                 visual_width: int,
                 visual_head: int,
                 visual_layers: int,
                 attn_window: int,
                 prompt_prefix: int,
                 prompt_postfix: int,
                 device):
        super().__init__()

        self.num_class = num_class
        self.visual_length = visual_length
        self.visual_width = visual_width
        self.embed_dim = embed_dim
        self.attn_window = attn_window
        self.prompt_prefix = prompt_prefix
        self.prompt_postfix = prompt_postfix
        self.device = device

        self.temporal = Transformer(
            width=visual_width,
            layers=visual_layers,
            heads=visual_head,
            attn_mask=self.build_attention_mask(self.attn_window)
        )

        width = int(visual_width / 2)
        self.gc1 = GraphConvolution(visual_width, width, residual=True)
        self.gc2 = GraphConvolution(width, width, residual=True)
        self.gc3 = GraphConvolution(visual_width, width, residual=True)
        self.gc4 = GraphConvolution(width, width, residual=True)
        self.disAdj = DistanceAdj(device=device)
        self.linear = nn.Linear(visual_width, visual_width)
        self.gelu = QuickGELU()

        self.mlp1 = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(visual_width, visual_width * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(visual_width * 4, visual_width))
        ]))
        self.mlp2 = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(visual_width, visual_width * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(visual_width * 4, visual_width))
        ]))
        self.classifier = nn.Linear(visual_width, 1)

        # self.clipmodel, _ = clip.load("ViT-B/16", device)
        # for clip_param in self.clipmodel.parameters():
        #     clip_param.requires_grad = False

        # 核心修改：只加载 LLM2CLIP 的投影层 (Adaptor)
        # 步骤 1: 加载预训练的投影模型 [cite: 434]
        # self.llm2clip_proj = AutoModel.from_pretrained(
        #     "/home/xuchen/Project/VadCLIP-main/Models/LLM2CLIP-Openai-B-16", 
        #     torch_dtype=torch.float32, # 使用 float32 保证训练稳定性
        #     trust_remote_code=True
        # )
        # # 步骤 2: 将模型内部的所有参数设置为可学习
        # # 这确保了在训练过程中，get_text_features 内部调用的 text_adapter 会被更新
        # for param in self.llm2clip_proj.parameters():
        #     param.requires_grad = True

        
        
        # 步骤 2: 提取出其中的 text_adapter (可学习的部分) [cite: 487, 567]
        # 这一层负责将 4096 维映射到 1280 维。
        # 设置 requires_grad=True，使其在训练中可以微调。
        # self.text_adapter = llm2clip_proj.text_adapter
        # for param in self.text_adapter.parameters():
        #     param.requires_grad = True # 变为可学习 [cite: 587]

        # 1. 定义结构 (必须与 Openai-B-16 的 TextProj 结构完全一致)
        self.text_adapter = TextProj(embedding_dim=4096, output_dim=1280)

        # 2. 核心：从本地的 Openai-B-16 加载预训练好的“翻译”知识
        print("正在从 Openai-B-16 加载预训练对齐权重...")
        checkpoint_path = "/home/xuchen/Project/VadCLIP-main/Models/LLM2CLIP-Openai-B-16"
        
        # 加载官方模型
        pretrained_cfg = AutoModel.from_pretrained(checkpoint_path, trust_remote_code=True)
        
        # 将官方 text_adapter 的权重复制给你的 text_adapter
        # 这样你的 4096 -> 512 映射一上来就是有意义的
        self.text_adapter.load_state_dict(pretrained_cfg.text_adapter.state_dict())
        
        # 3. 新增：定义 1280 -> 512 的最终投影层，将 LLM2CLIP 空间转为你的 VAD 空间
        # self.feat_downsample = nn.Linear(1280, 512)
        self.feat_refine = RefineProj(in_dim=1280, out_dim=512, num_layers=2)

        # 4. 全部设为可学习
        for param in self.text_adapter.parameters():
            param.requires_grad = True
        self.feat_refine.requires_grad = True


        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07)) # 学习的 logit scale 参数 [cite: 567]
        
        self.frame_position_embeddings = nn.Embedding(visual_length, visual_width)
        #self.text_prompt_embeddings = nn.Embedding(77, self.embed_dim)

        self.initialize_parameters()

    def initialize_parameters(self):
        #nn.init.normal_(self.text_prompt_embeddings.weight, std=0.01)
        nn.init.normal_(self.frame_position_embeddings.weight, std=0.01)

    def build_attention_mask(self, attn_window):
        # lazily create causal attention mask, with full attention between the vision tokens
        # pytorch uses additive attention mask; fill with -inf
        mask = torch.empty(self.visual_length, self.visual_length)
        mask.fill_(float('-inf'))
        for i in range(int(self.visual_length / attn_window)):
            if (i + 1) * attn_window < self.visual_length:
                mask[i * attn_window: (i + 1) * attn_window, i * attn_window: (i + 1) * attn_window] = 0
            else:
                mask[i * attn_window: self.visual_length, i * attn_window: self.visual_length] = 0

        return mask

    def adj4(self, x, seq_len):
        soft = nn.Softmax(1)
        x2 = x.matmul(x.permute(0, 2, 1)) # B*T*T
        x_norm = torch.norm(x, p=2, dim=2, keepdim=True)  # B*T*1
        x_norm_x = x_norm.matmul(x_norm.permute(0, 2, 1))
        x2 = x2/(x_norm_x+1e-20)
        output = torch.zeros_like(x2)
        if seq_len is None:
            for i in range(x.shape[0]):
                tmp = x2[i]
                adj2 = tmp
                adj2 = F.threshold(adj2, 0.7, 0)
                adj2 = soft(adj2)
                output[i] = adj2
        else:
            for i in range(len(seq_len)):
                tmp = x2[i, :seq_len[i], :seq_len[i]]
                adj2 = tmp
                adj2 = F.threshold(adj2, 0.7, 0)
                adj2 = soft(adj2)
                output[i, :seq_len[i], :seq_len[i]] = adj2

        return output

    def encode_video(self, images, padding_mask, lengths):
        images = images.to(torch.float)
        position_ids = torch.arange(self.visual_length, device=self.device)
        position_ids = position_ids.unsqueeze(0).expand(images.shape[0], -1)
        frame_position_embeddings = self.frame_position_embeddings(position_ids)
        frame_position_embeddings = frame_position_embeddings.permute(1, 0, 2)
        images = images.permute(1, 0, 2) + frame_position_embeddings

        x, _ = self.temporal((images, None))
        x = x.permute(1, 0, 2)

        adj = self.adj4(x, lengths)
        disadj = self.disAdj(x.shape[0], x.shape[1])
        x1_h = self.gelu(self.gc1(x, adj))
        x2_h = self.gelu(self.gc3(x, disadj))

        x1 = self.gelu(self.gc2(x1_h, adj))
        x2 = self.gelu(self.gc4(x2_h, disadj))

        x = torch.cat((x1, x2), 2)
        x = self.linear(x)

        return x

    # def encode_textprompt(self, text):
    #     word_tokens = clip.tokenize(text).to(self.device)
    #     word_embedding = self.clipmodel.encode_token(word_tokens)
    #     text_embeddings = self.text_prompt_embeddings(torch.arange(77).to(self.device)).unsqueeze(0).repeat([len(text), 1, 1])
    #     text_tokens = torch.zeros(len(text), 77).to(self.device)

    #     for i in range(len(text)):
    #         ind = torch.argmax(word_tokens[i], -1)
    #         text_embeddings[i, 0] = word_embedding[i, 0]
    #         text_embeddings[i, self.prompt_prefix + 1: self.prompt_prefix + ind] = word_embedding[i, 1: ind]
    #         text_embeddings[i, self.prompt_prefix + ind + self.prompt_postfix] = word_embedding[i, ind]
    #         text_tokens[i, self.prompt_prefix + ind + self.prompt_postfix] = word_tokens[i, ind]

    #     text_features = self.clipmodel.encode_text(text_embeddings, text_tokens)

    #     return text_features

# 步骤 7: 替代旧的可学习 Prompt 逻辑 [cite: 186, 193]
    def encode_text_llm2clip(self, text_list):
        """
        替代原本的 Tokenizer + Embedding + Learnable Prompt [cite: 187, 188]
        """
        # 1. 词法处理 + 语义增强：通过 LLM2Vec 生成池化后的 LLM 嵌入 [cite: 535]
        text_emb = self.l2v.encode(text_list, convert_to_tensor=True).to(self.device)

        # 2. 核心修正：将 bfloat16 转换为 float32
        # 适配器内部的 LayerNorm 往往需要 float32 精度
        text_emb = text_emb.to(torch.float32)

        # 2. 维度投影：使用 LLM2CLIP Adaptor 映射到对齐空间 (1280维) [cite: 487, 567]
        with torch.no_grad():
            text_features = self.llm2clip_proj.get_text_features(text_emb)
        return text_features
    
    def forward(self, visual, padding_mask,raw_text_features , lengths):
        visual_features = self.encode_video(visual, padding_mask, lengths)
        logits1 = self.classifier(visual_features + self.mlp2(visual_features))

        # text_features_ori = self.encode_textprompt(text)
        # 步骤 8: 获取 LLM2CLIP 文本特征 (输入为 label_map 里的句子列表)
        # text_features_ori = self.encode_text_llm2clip(text)

        # 步骤 3: 使用可学习的适配器处理传入的静态 LLM 特征
        # raw_text_features 是从 .pt 文件加载的 4096 维张量
        # text_features_ori = self.text_adapter(raw_text_features.to(self.device))
        # --- 核心修改：使用官方接口 get_text_features 提取特征 ---
        # 步骤 3: raw_text_features 是输入的 4096 维 Tensor
        # 直接调用接口将其映射为 1280 维对齐特征
        # text_features_ori = self.llm2clip_proj.get_text_features(
        #     raw_text_features.to(self.device).to(torch.float32)
        # )

        # --- 4096 -> 512 核心映射 ---
        # 直接将预提取的 4096 维特征喂给适配器
        # raw_text_features 必须是 [14, 4096] 的 float32 Tensor
        # text_features_ori = self.text_adapter(raw_text_features.to(self.device).float())
        # --- 4096 -> 1280 -> 512 逻辑 ---
        # 步骤 1: 原始语义映射 (利用 LLM2CLIP 的 1280 维知识)
        x_1280 = self.text_adapter(raw_text_features.to(self.device).float())
        
        # 步骤 2: 降维到 512 (适配视频端维度)
        text_features_ori = self.feat_refine(x_1280)
        
        # 对齐精度 (bfloat16) 以便后续点积
        text_features_ori = text_features_ori.to(dtype=visual_features.dtype)

        text_features = text_features_ori
        logits_attn = logits1.permute(0, 2, 1)
        visual_attn = logits_attn @ visual_features
        visual_attn = visual_attn / visual_attn.norm(dim=-1, keepdim=True)
        visual_attn = visual_attn.expand(visual_attn.shape[0], text_features_ori.shape[0], visual_attn.shape[2])
        text_features = text_features_ori.unsqueeze(0)
        text_features = text_features.expand(visual_attn.shape[0], text_features.shape[1], text_features.shape[2])
        text_features = text_features + visual_attn
        text_features = text_features + self.mlp1(text_features)

        visual_features_norm = visual_features / visual_features.norm(dim=-1, keepdim=True)
        text_features_norm = text_features / text_features.norm(dim=-1, keepdim=True)
        text_features_norm = text_features_norm.permute(0, 2, 1)
        # logits2 = visual_features_norm @ text_features_norm.type(visual_features_norm.dtype) / 0.07
        logits2 = visual_features_norm @ text_features_norm.type(visual_features_norm.dtype) / self.logit_scale.exp()
        

        return text_features_ori, logits1, logits2
    