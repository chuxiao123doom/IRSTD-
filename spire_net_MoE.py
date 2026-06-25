"""SPIRE-Net: IR small-target heatmap head (checkpoint-compatible with P2P_Lite_v7_6)."""
import torch
import torch.nn as nn

from modules.ConditionalChannelWeighting import OptimizedConditionalChannelWeighting
from modules.LA_OCCW import LA_OptimizedConditionalChannelWeighting
from mamba_ssm import Mamba
from model.freq import get_freq_indices
from model.freq import MultiSpectralAttentionLayer
from model.freq import MultiSpectralDCTLayer
from utils.diffusion_annotation import Diffusion_Annotation, post_process
BN_MOMENTUM = 0.1

class FrequencyFusionModule(nn.Module):
    def __init__(self, channels, r=4):
        super().__init__()
        self.r = r
        # 可学习的通道权重
        self.freq_weight = nn.Parameter(torch.ones(1, channels, 1, 1) * 0.1) 
        
    def forward(self, x):
        orig_dtype = x.dtype
        device = x.device
        
        # 🌟 防御 1：显式转换为 complex64，绕过 cuFFT 的实数转复数底层 Bug
        x_calc = x.to(torch.complex64).contiguous()
        
        try:
            # 尝试在 GPU 上进行 FFT
            fft_x = torch.fft.fft2(x_calc, norm="ortho")
        except RuntimeError:
            # 🌟 防御 2：如果 GPU 驱动依然崩溃，瞬间切到 CPU 计算
            # 这个特征图很小，CPU 计算几乎不拖慢速度
            x_cpu = x_calc.cpu()
            fft_x = torch.fft.fft2(x_cpu, norm="ortho").to(device)
            
        # 2. 频谱中心化
        fft_x_shifted = torch.fft.fftshift(fft_x)
        
        # 3. 构建高通掩码 (保持 float32)
        B, C, H, W = x_calc.shape
        mask = torch.ones((1, 1, H, W), device=device, dtype=torch.float32)
        center_h, center_w = H // 2, W // 2
        mask[:, :, center_h-self.r : center_h+self.r, 
                   center_w-self.r : center_w+self.r] = 0.1 
        
        # 4. 施加掩码
        fft_x_filtered = fft_x_shifted * mask
        
        try:
            # 5. 逆变换回空间域 (尝试 GPU)
            fft_x_ishift = torch.fft.ifftshift(fft_x_filtered)
            x_high_freq = torch.fft.ifft2(fft_x_ishift, norm="ortho").real
        except RuntimeError:
            # 逆变换 CPU 备选方案
            fft_x_ishift_cpu = torch.fft.ifftshift(fft_x_filtered.cpu())
            x_high_freq = torch.fft.ifft2(fft_x_ishift_cpu, norm="ortho").real.to(device)
            
        # 6. 安全转回原类型并融合
        x_high_freq = x_high_freq.to(orig_dtype)
        out = x + x_high_freq * self.freq_weight
        
        return out

def channel_shuffle(x, groups):
    b, c, h, w = x.size()
    x = x.view(b, groups, c // groups, h, w).transpose(1, 2).contiguous()
    return x.view(b, -1, h, w)


class ShuffleUnit(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.stride = stride
        assert stride in (1, 2)
        branch_channels = out_channels // 2

        if stride > 1:
            self.branch1 = nn.Sequential(
                nn.Conv2d(in_channels, in_channels, 3, stride=stride, padding=1,
                          groups=in_channels, bias=False),
                nn.BatchNorm2d(in_channels, momentum=BN_MOMENTUM),
                nn.Conv2d(in_channels, branch_channels, 1, bias=False),
                nn.BatchNorm2d(branch_channels, momentum=BN_MOMENTUM),
                nn.ReLU(inplace=True),
            )
        else:
            self.branch1 = nn.Sequential()

        in_ch = branch_channels if stride == 1 else in_channels
        self.branch2 = nn.Sequential(
            nn.Conv2d(in_ch, branch_channels, 1, bias=False),
            nn.BatchNorm2d(branch_channels, momentum=BN_MOMENTUM),
            nn.ReLU(inplace=True),
            nn.Conv2d(branch_channels, branch_channels, 3, stride=stride, padding=1,
                      groups=branch_channels, bias=False),
            nn.BatchNorm2d(branch_channels, momentum=BN_MOMENTUM),
            nn.Conv2d(branch_channels, branch_channels, 1, bias=False),
            nn.BatchNorm2d(branch_channels, momentum=BN_MOMENTUM),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        if self.stride > 1:
            out = torch.cat((self.branch1(x), self.branch2(x)), dim=1)
        else:
            x1, x2 = x.chunk(2, dim=1)
            out = torch.cat((x1, self.branch2(x2)), dim=1)
        return channel_shuffle(out, 2)


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes, momentum=BN_MOMENTUM)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes, momentum=BN_MOMENTUM)
        self.conv3 = nn.Conv2d(planes, planes * self.expansion, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion, momentum=BN_MOMENTUM)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.downsample is not None:
            residual = self.downsample(x)
        out = self.relu(out + residual)
        return out


class OCCW_StageModule(nn.Module):
    """Multi-scale fusion stage (OCCW + shuffle)."""

    def __init__(self, input_branches, output_branches, c):
        super().__init__()
        self.input_branches = input_branches
        self.output_branches = output_branches
        self.branches = nn.ModuleList()

        for i in range(self.input_branches):
            w = c * (2 ** i)
            self.branches.append(nn.Sequential(
                OptimizedConditionalChannelWeighting(w, 1, 4, with_cp=False),
                LA_OptimizedConditionalChannelWeighting(w, 1, 4, with_cp=False),
                ShuffleUnit(in_channels=w, out_channels=w, stride=1),
            ))

        self.fuse_layers = nn.ModuleList()
        for i in range(self.output_branches):
            fuse_row = nn.ModuleList()
            for j in range(self.input_branches):
                if i == j:
                    fuse_row.append(nn.Identity())
                elif i < j:
                    fuse_row.append(nn.Sequential(
                        nn.Conv2d(c * (2 ** j), c * (2 ** i), 1, bias=False),
                        nn.BatchNorm2d(c * (2 ** i), momentum=BN_MOMENTUM),
                        nn.Upsample(scale_factor=2 ** (j - i), mode='nearest'),
                    ))
                else:
                    ops = []
                    for k in range(i - j):
                        if k == i - j - 1:
                            ops.append(nn.Sequential(
                                nn.Conv2d(c * (2 ** j), c * (2 ** i), 3, stride=2, padding=1, bias=False),
                                nn.BatchNorm2d(c * (2 ** i), momentum=BN_MOMENTUM),
                            ))
                        else:
                            ops.append(nn.Sequential(
                                nn.Conv2d(c * (2 ** j), c * (2 ** j), 3, stride=2, padding=1, bias=False),
                                nn.BatchNorm2d(c * (2 ** j), momentum=BN_MOMENTUM),
                                nn.ReLU(inplace=True),
                            ))
                    fuse_row.append(nn.Sequential(*ops))
            self.fuse_layers.append(fuse_row)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = [branch(xi) for branch, xi in zip(self.branches, x)]
        x_fused = []
        for i, fuse_row in enumerate(self.fuse_layers):
            y = x[0] if i == 0 else fuse_row[0](x[0])
            for j in range(self.input_branches):
                y = y + (x[j] if i == j else fuse_row[j](x[j]))
            x_fused.append(self.relu(y))
        return x_fused


class SPIRENet(nn.Module):
    """
    Heatmap network for IR point targets.
    State dict keys match former ``P2P_Lite_v7_6`` (load with ``strict=True``).
    """

    def __init__(self, base_channel: int = 32, num_joints: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64, momentum=BN_MOMENTUM)
        self.conv2 = nn.Conv2d(64, 64, 3, stride=2, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(64, momentum=BN_MOMENTUM)
        self.relu = nn.ReLU(inplace=True)

        downsample = nn.Sequential(
            nn.Conv2d(64, 256, 1, stride=1, bias=False),
            nn.BatchNorm2d(256, momentum=BN_MOMENTUM),
        )
        self.layer1 = nn.Sequential(
            Bottleneck(64, 64, downsample=downsample),
            ShuffleUnit(256, 256, stride=1),
            ShuffleUnit(256, 256, stride=1),
            ShuffleUnit(256, 256, stride=1),
        )

        self.transition1 = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(256, base_channel, 3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(base_channel, momentum=BN_MOMENTUM),
                nn.ReLU(inplace=True),
            ),
        ])
        self.stage2 = OCCW_StageModule(input_branches=1, output_branches=1, c=base_channel)
        #self.freq_fusion = FrequencyFusionModule(channels=base_channel, r=4)
        #self.stage2 = OCCW_StageModule(input_branches=1, output_branches=1, c=base_channel)
        self.stage3 = DecoupledStage3(dim=base_channel)#频率和mamba联合
        self.stage4 = nn.Sequential(
            OCCW_StageModule(input_branches=1, output_branches=1, c=base_channel),
        )
        self.final_layer = nn.Conv2d(base_channel, num_joints, 1, stride=1)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.layer1(x)
        x = [trans(x) for trans in self.transition1]
        #x[0] = self.freq_fusion(x[0])
        x = self.stage2(x)
        x = self.stage3(x)  # <--- 你的解耦并行模块在这里大显身手！
        x = self.stage4(x)
        return self.final_layer(x[0])

class TransSSM_Light(nn.Module):
    """
    轻量化版 Mamba 扫描模块
    优化：砍掉无效的通道翻转、引入 Batch 并行双向扫描、支持非对称通道拆分
    """
    def __init__(self, dim, groups=4, d_state=16, d_conv=3, expand=1, mamba_ratio=0.5):
        super().__init__()
        self.groups = groups
        
        # 支持非对称拆分，比如 mamba_ratio=0.25 (1/4给Mamba, 3/4给ECA)
        self.dim_mamba = int(dim * mamba_ratio)
        self.dim_eca = dim - self.dim_mamba

        # 分支1：通道注意力
        self.attn1 = ECA(self.dim_eca)

        # 分支2：局部卷积 + 双向 Mamba
        self.conv = nn.Sequential(
            nn.Conv2d(self.dim_mamba, self.dim_mamba, kernel_size=3, padding=1, groups=self.dim_mamba),
            nn.BatchNorm2d(self.dim_mamba),
            nn.SiLU(inplace=True)
        )
        
        self.mamba = Mamba(
            d_model=self.dim_mamba,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand
        )

    def channel_shuffle(self, x, groups):
        b, c, h, w = x.shape
        x = x.reshape(b, groups, c // groups, h, w)
        x = x.permute(0, 2, 1, 3, 4).reshape(b, c, h, w)
        return x

    def forward(self, x):
        B, C, H, W = x.shape
        identity = x

        # ---------- 1. 通道分离 ----------
        x_eca = x[:, :self.dim_eca]
        x_mamba = x[:, self.dim_eca:]

        # ---------- 2. 分支1：通道注意力 ----------
        x_eca = self.attn1(x_eca)

        # ---------- 3. 分支2：并行双向 Mamba 扫描 ----------
        x_mamba = self.conv(x_mamba)
        n_tokens = H * W
        
        # 序列化：(B, C_mamba, H, W) -> (B, L, C_mamba)
        x_flat = x_mamba.reshape(B, self.dim_mamba, n_tokens).transpose(-1, -2)

        # 仅保留正向和空间逆向，抛弃昂贵且无用的通道翻转
        f_ori = x_flat
        f_sp  = torch.flip(x_flat, dims=[1]) # 沿序列维翻转（空间逆序）

        # 🚀 核心优化：利用 Batch 维度并行推理，充分榨干 GPU 算力！
        # shape 变为 (2B, L, C_mamba)
        f_concat = torch.cat([f_ori, f_sp], dim=0) 
        
        # 一次性穿过 Mamba
        y_concat = self.mamba(f_concat)
        
        # 拆分回两部分 (B, L, C_mamba)
        y_ori, y_sp = torch.chunk(y_concat, 2, dim=0)

        # 逆翻转回原始坐标空间
        y_sp = torch.flip(y_sp, dims=[1])

        # 融合 2 个方向的扫描结果
        y_fused = (y_ori + y_sp) / 2.0
        
        # 恢复为特征图
        y_fused = y_fused.transpose(-1, -2).reshape(B, self.dim_mamba, H, W)

        # ---------- 4. 通道拼接、残差与混洗 ----------
        out = torch.cat([x_eca, y_fused], dim=1)   
        out = out + identity                       
        out = self.channel_shuffle(out, self.groups) 

        return out
    


class ECA(nn.Module):
    """高效通道注意力 (Efficient Channel Attention)"""
    def __init__(self, channels, gamma=2, b=1):
        super().__init__()
        t = int(abs((torch.log2(torch.tensor(channels, dtype=torch.float32)) + b) / gamma))
        k = t if t % 2 else t + 1
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=k//2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = self.avg_pool(x)
        y = self.conv(y.squeeze(-1).transpose(-1, -2)).transpose(-1, -2).unsqueeze(-1)
        return x * self.sigmoid(y)
    
class DecoupledStage3(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.router = MultiSpectralAttentionLayer(
            channel=dim, 
            dct_h=14, 
            dct_w=14, 
            reduction=4, 
            freq_sel_method='top16'
        )
        self.expert_cnn = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=False),
            nn.BatchNorm2d(dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(dim, dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim)
        )
        self.expert_lowfreq = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim, bias=False),
            nn.BatchNorm2d(dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(dim, dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(dim, dim, kernel_size=3, padding=2, dilation=2, groups=dim, bias=False),
            nn.BatchNorm2d(dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(dim, dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim),
        )
    def forward(self, x):
        feat = x[0]
        W = self.get_routing_weight(feat) 
        feat_for_cnn = feat * W
        feat_for_low = feat * (1.0 - W)
        out_cnn = self.expert_cnn(feat_for_cnn)
        out_low = self.expert_lowfreq(feat_for_low)
        out_fused = out_cnn + out_low
        out_final = out_fused + feat
        return [out_final]

    def get_routing_weight(self, x):
        """
        这个函数用于从你的 FcaNet 中单独把权重矩阵 (0~1) 抽出来。
        因为你发给我的 FcaNet 代码中，forward 最终 return 的是 x * y.expand_as(x)
        我们需要单独拿到那个 y。
        """
        n, c, h, w = x.shape
        x_pooled = x
        if h != self.router.dct_h or w != self.router.dct_w:
            x_pooled = torch.nn.functional.adaptive_avg_pool2d(x, (self.router.dct_h, self.router.dct_w))
        
        # 过 DCT 层
        y = self.router.dct_layer(x_pooled)
        # 过全连接门控层，得到 0~1 的权重
        y = self.router.fc(y).view(n, c, 1, 1)
        return y

class TrueFFTSeparator(nn.Module):
    """
    基于真实 2D-FFT 的严格高低频解耦器 (带 Gaussian 滤波器平滑过渡)
    """
    def __init__(self, cutoff_radius=8.0):
        super().__init__()
        # 截止频率半径，决定了多少频率算"低频"，多少算"高频"
        # 建议取值：特征图分辨率的 1/8 到 1/4 (比如 128x128 的图，设为 8 到 16)
        self.r = cutoff_radius 

    def forward(self, x):
        B, C, H, W = x.shape
        orig_dtype = x.dtype
        device = x.device
        
        # 1. 安全转为 complex64，防 cuFFT 崩溃
        x_calc = x.to(torch.complex64).contiguous()
        
        try:
            # 2. 真实 2D-FFT
            fft_x = torch.fft.fft2(x_calc, norm="ortho")
        except RuntimeError:
            # Fallback to CPU
            fft_x = torch.fft.fft2(x_calc.cpu(), norm="ortho").to(device)
            
        fft_x_shifted = torch.fft.fftshift(fft_x)
        
        # 3. 动态生成高斯低通掩码 (Gaussian Low-pass Mask)
        # 相比于非0即1的硬截断，高斯掩码能避免空间域产生"振铃效应(Ringing artifact)"
        Y = torch.arange(H, device=device) - H // 2
        X = torch.arange(W, device=device) - W // 2
        Y, X = torch.meshgrid(Y, X, indexing='ij')
        D2 = X**2 + Y**2 # 距离频谱中心的距离平方
        
        # 高斯低通滤波器公式: H(u,v) = e^(-D^2 / (2 * D0^2))
        mask_low = torch.exp(-D2 / (2 * (self.r ** 2))) 
        mask_low = mask_low.view(1, 1, H, W).to(torch.float32)
        
        # 高斯高通滤波器公式: 1 - H(u,v)
        mask_high = 1.0 - mask_low

        # 4. 频域滤波分配
        fft_low = fft_x_shifted * mask_low
        fft_high = fft_x_shifted * mask_high
        
        # 5. 逆变换回空间域
        try:
            x_low = torch.fft.ifft2(torch.fft.ifftshift(fft_low), norm="ortho").real
            x_high = torch.fft.ifft2(torch.fft.ifftshift(fft_high), norm="ortho").real
        except RuntimeError:
            x_low = torch.fft.ifft2(torch.fft.ifftshift(fft_low.cpu()), norm="ortho").real.to(device)
            x_high = torch.fft.ifft2(torch.fft.ifftshift(fft_high.cpu()), norm="ortho").real.to(device)

        # 返回严格解耦的高频和低频
        return x_low.to(orig_dtype), x_high.to(orig_dtype)
    
import torch
import torch.nn as nn
import torch.nn.functional as F
# 假设你原来的依赖都已经导入
# from utils.diffusion_annotation import Diffusion_Annotation, post_process

BN_MOMENTUM = 0.1

class SPIRENet_DualStream(nn.Module):
    """
    空频双流联合演化网络 (包含主干概率流与极轻量掩码流)
    """
    def __init__(self, base_channel: int = 32, num_joints: int = 1):
        super().__init__()
        
        # ==========================================
        # 1. 编码器部分 (保持你原来的优秀架构不变)
        # ==========================================
        self.conv1 = nn.Conv2d(3, 64, 3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64, momentum=BN_MOMENTUM)
        self.conv2 = nn.Conv2d(64, 64, 3, stride=2, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(64, momentum=BN_MOMENTUM)
        self.relu = nn.ReLU(inplace=True)

        downsample = nn.Sequential(
            nn.Conv2d(64, 256, 1, stride=1, bias=False),
            nn.BatchNorm2d(256, momentum=BN_MOMENTUM),
        )
        self.layer1 = nn.Sequential(
            Bottleneck(64, 64, downsample=downsample),
            ShuffleUnit(256, 256, stride=1),
            ShuffleUnit(256, 256, stride=1),
            ShuffleUnit(256, 256, stride=1),
        )

        self.transition1 = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(256, base_channel, 3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(base_channel, momentum=BN_MOMENTUM),
                nn.ReLU(inplace=True),
            ),
        ])
        self.stage2 = OCCW_StageModule(input_branches=1, output_branches=1, c=base_channel)
        
        # 你的核心创新模块：频率和 Mamba 联合
        self.stage3 = DecoupledStage3(dim=base_channel) 
        
        self.stage4 = nn.Sequential(
            OCCW_StageModule(input_branches=1, output_branches=1, c=base_channel),
        )
        
        # ==========================================
        # 2. 解码器部分 (双流输出)
        # ==========================================
        # 分支 1：主干概率流 (原有的 Heatmap 预测)
        self.final_layer = nn.Conv2d(base_channel, num_joints, 1, stride=1)

        # 分支 2：轻量化掩码流 (新增的像素恢复旁支)
        # 输入是 深层特征(base_channel) + 概率图(num_joints)
        in_channels_mask = base_channel + num_joints
        self.mask_branch = nn.Sequential(
            # 降维并融合特征
            nn.Conv2d(in_channels_mask, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16, momentum=BN_MOMENTUM),
            nn.ReLU(inplace=True),
            # 深度可分离卷积，提取边缘轮廓且极度省参数
            nn.Conv2d(16, 16, kernel_size=3, padding=1, groups=16, bias=False),
            nn.Conv2d(16, 1, kernel_size=1) # 输出 1 通道的 Mask
        )

    def forward(self, x):
        # 获取输入原图的尺寸，方便掩码插值放大
        _, _, H, W = x.shape 

        # --- 特征编码 ---
        x_feat = self.relu(self.bn1(self.conv1(x)))
        x_feat = self.relu(self.bn2(self.conv2(x_feat)))
        x_feat = self.layer1(x_feat)
        x_feat = [trans(x_feat) for trans in self.transition1]
        x_feat = self.stage2(x_feat)
        x_feat = self.stage3(x_feat)  # 经过频率域模块过滤
        x_feat = self.stage4(x_feat)
        
        deep_feature = x_feat[0] # 尺寸: (B, 32, H/4, W/4)

        # --- 分支 1：生成概率响应图 ---
        raw_heatmap = self.final_layer(deep_feature) 
        prob_gate = torch.sigmoid(raw_heatmap) # 将响应图约束到 0~1 作为门控权重

        # --- 分支 2：生成像素级掩码 ---
        # 核心设计：硬解耦拼接！使用 .detach() 防止掩码流破坏编码器和概率流
        guided_feat = torch.cat([deep_feature.detach(), prob_gate.detach()], dim=1) 
        
        # 极浅层解码网络推理
        mask_low_res = self.mask_branch(guided_feat)
        
        # 将 Mask 放大回原图尺寸
        mask_out = F.interpolate(mask_low_res, size=(H, W), mode='bilinear', align_corners=False)

        # 返回未激活的 raw_heatmap (算 MSE Loss) 和未激活的 mask_out (算 SoftIoU/BCE Loss)
        return raw_heatmap, mask_out