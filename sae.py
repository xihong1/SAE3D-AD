import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.autograd as autograd


class BaseAutoencoder(nn.Module):
    """Base class for autoencoder models."""

    def __init__(self, cfg):
        super().__init__()

        self.cfg = cfg
        torch.manual_seed(self.cfg["seed"]) # 设置随机种子，保证可重现性
        #解码器和编码器的偏置   act_size输入输出维度   dict_size字典大小（隐藏层维度））
        self.b_dec = nn.Parameter(torch.zeros(self.cfg["act_size"]))
        self.b_enc = nn.Parameter(torch.zeros(self.cfg["dict_size"]))
        #权重
        self.W_enc = nn.Parameter(
            torch.nn.init.kaiming_uniform_(
                torch.empty(self.cfg["act_size"], self.cfg["dict_size"])
            )
        )
        self.W_dec = nn.Parameter(
            torch.nn.init.kaiming_uniform_(
                torch.empty(self.cfg["dict_size"], self.cfg["act_size"])
            )
        )
        self.W_dec.data[:] = self.W_enc.t().data  #将解码器权重设为编码器权重的转置
        self.W_dec.data[:] = self.W_dec / self.W_dec.norm(dim=-1, keepdim=True) #对解码器权重进行行归一化
        self.num_batches_not_active = torch.zeros((self.cfg["dict_size"],)).to(
            cfg["device"]
        )  #追踪每个字典元素有多少批次没有被激活

        self.to(cfg["dtype"]).to(cfg["device"])

    def preprocess_input(self, x):
        if self.cfg.get("input_unit_norm", False):
            x_mean = x.mean(dim=-1, keepdim=True)
            x = x - x_mean
            x_std = x.std(dim=-1, keepdim=True)
            x = x / (x_std + 1e-5)    #标准化
            return x, x_mean, x_std
        else:
            return x, None, None

    def postprocess_output(self, x_reconstruct, x_mean, x_std):
        if self.cfg.get("input_unit_norm", False):
            x_reconstruct = x_reconstruct * x_std + x_mean  #反向标准化
        return x_reconstruct

    @torch.no_grad()
    def make_decoder_weights_and_grad_unit_norm(self):
        W_dec_normed = self.W_dec / self.W_dec.norm(dim=-1, keepdim=True)  # 归一化的权重
        # 计算梯度在权重方向上的投影
        W_dec_grad_proj = (self.W_dec.grad * W_dec_normed).sum(
            -1, keepdim=True
        ) * W_dec_normed
        self.W_dec.grad -= W_dec_grad_proj  #从梯度中减去投影部分
        self.W_dec.data = W_dec_normed  #更新权重为归一化版本

    def update_inactive_features(self, acts):  #用于记录每个特征连续未被激活的次数
        self.num_batches_not_active += (acts.sum(0) == 0).float() #不活跃特征计数器
        self.num_batches_not_active[acts.sum(0) > 0] = 0  #活跃特征计数器重置为0


class BatchTopKSAE(BaseAutoencoder):
    def __init__(self, cfg):
        super().__init__(cfg)

    def forward(self, x, use_threshold=False, threshold=None):
        x, x_mean, x_std = self.preprocess_input(x)

        x_cent = x - self.b_dec   ##############
        acts = F.relu(x_cent @ self.W_enc)    ##############  [batch_size, dict_size]

        if use_threshold and threshold is not None:
            print(f"使用阈值过滤模式，threshold={threshold}")
            # 使用全局通用阈值进行激活判断
            acts_topk = torch.where(acts > threshold, acts, torch.zeros_like(acts))
        else:
            # 使用 Batch Top-K 稀疏化
            acts_topk = torch.topk(acts.flatten(), self.cfg["top_k"] * x.shape[0], dim=-1)
            acts_topk = (
                torch.zeros_like(acts.flatten())
                .scatter(-1, acts_topk.indices, acts_topk.values)
                .reshape(acts.shape)
            )

        x_reconstruct = acts_topk @ self.W_dec + self.b_dec # 使用top k进行重建
        self.update_inactive_features(acts_topk)
        output = self.get_loss_dict(x, x_reconstruct, acts, acts_topk, x_mean, x_std)
        return output

    def get_loss_dict(self, x, x_reconstruct, acts, acts_topk, x_mean, x_std):
        l2_loss = (x_reconstruct.float() - x.float()).pow(2).mean()
        l1_norm = acts_topk.float().abs().sum(-1).mean()  # L1范数
        l1_loss = self.cfg["l1_coeff"] * l1_norm   #加权L1损失
        l0_norm = (acts_topk > 0).float().sum(-1).mean()   # L0稀疏度统计
        aux_loss = self.get_auxiliary_loss(x, x_reconstruct, acts)  #辅助损失
        loss = l2_loss + l1_loss + aux_loss
        num_dead_features = (
            self.num_batches_not_active > self.cfg["n_batches_to_dead"]    
        ).sum()   #超过阈值认为特征"死亡"
        sae_out = self.postprocess_output(x_reconstruct, x_mean, x_std) #输出反标准化
        output = {
            "sae_out": sae_out,
            "feature_acts": acts_topk,
            "num_dead_features": num_dead_features,
            "loss": loss,
            "l1_loss": l1_loss,
            "l2_loss": l2_loss,
            "l0_norm": l0_norm,
            "l1_norm": l1_norm,
            "aux_loss": aux_loss,
        }
        return output

    def get_auxiliary_loss(self, x, x_reconstruct, acts):   #防止特征死亡
        dead_features = self.num_batches_not_active >= self.cfg["n_batches_to_dead"]  #布尔张量，标记被认为"死亡"的特征
        if dead_features.sum() > 0:
            residual = x.float() - x_reconstruct.float()  #重建残差
            acts_topk_aux = torch.topk(
                acts[:, dead_features],  #死亡特征的原始激活值
                min(self.cfg["top_k_aux"], dead_features.sum()), #选择数量
                dim=-1,
            )   #选择死亡特征中最大的 K 个激活值
            acts_aux = torch.zeros_like(acts[:, dead_features]).scatter(
                -1, acts_topk_aux.indices, acts_topk_aux.values
            )  #辅助激活矩阵
            x_reconstruct_aux = acts_aux @ self.W_dec[dead_features]  #死亡特征的重构结果
            l2_loss_aux = (
                self.cfg["aux_penalty"]
                * (x_reconstruct_aux.float() - residual.float()).pow(2).mean()
            )   #让辅助重构结果尽可能接近残差，引导模型重新利用死亡特征
            return l2_loss_aux
        else:
            return torch.tensor(0, dtype=x.dtype, device=x.device) #没有死亡特征返回0