import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

# FFET: Frequency Feature-Enhanced Transformer
class FFET(nn.Module):
    def __init__(self, up_scale=4, dim=60, groups=5, num=4):
        super().__init__()
        self.conv_first = nn.Conv2d(3, dim, kernel_size=3, padding=1, bias=True)
        self.num = num
        self.body = nn.ModuleList()
        self.groups = groups
        for _ in range(groups):
            self.body.append(ResidualGroup(dim, num=num, wsize=16))
        self.conv_after_body = nn.Conv2d(dim, dim, kernel_size=3, padding=1)
        self.up = nn.Sequential(nn.Conv2d(dim, 3 * up_scale**2, kernel_size=3, padding=1), nn.PixelShuffle(up_scale))
        self.up_scale = up_scale

    def forward(self, x0):
        x = self.conv_first(x0)
        res = x
        for i in range(self.groups):
            x = self.body[i](x)
        x = self.conv_after_body(x) + res
        x = self.up(x)
        return x

    def load_state_dict(self, state_dict, strict=True):
        own_state = self.state_dict()
        for name, param in state_dict.items():
            if name in own_state:
                if isinstance(param, nn.Parameter):
                    param = param.data
                try:
                    own_state[name].copy_(param)
                except Exception:
                    if name.find('up') == -1:
                        raise RuntimeError('While copying the parameter named {}, whose dimensions in the model are {} and whose dimensions in the checkpoint are {}.'.format(name, own_state[name].size(), param.size()))
            elif strict:
                if name.find('up') == -1:
                    raise KeyError('unexpected key "{}" in state_dict'.format(name))


# Residual Group
class ResidualGroup(nn.Module):
    def __init__(self, dim, num=6, wsize=16):
        super().__init__()
        self.num = num
        self.body = nn.ModuleList()
        for i in range(num):
            self.body.append(ResidualBlock(dim, spatial=(i % 2 == 0), channel=(i % 2 == 1), window_sizes=wsize, shift=((i + 2) % 4 == 0)))
        self.conv_out = nn.Conv2d(dim, dim, kernel_size=1)

    def forward(self, x0):
        x = x0
        for i in range(self.num):
            x = self.body[i](x)
        x = self.conv_out(x)
        return x + x0


# FSCM or FCFM
class ResidualBlock(nn.Module):
    def __init__(self, dim, spatial=False, channel=False, window_sizes=8, shift=False):
        super().__init__()
        self.spatial = FSCM(dim, heads=2, wsize=window_sizes, shift=shift) if spatial else None
        self.channel = FCFM(dim, wsize=8) if channel else None
        self.window_sizes = window_sizes
        self.gdfn = GDFN(dim, ratio=2)

    def _pad_to_window_multiple(self, x, wsize):
        _, _, h, w = x.size()
        pad_h = (wsize - h % wsize) % wsize
        pad_w = (wsize - w % wsize) % wsize
        return F.pad(x, (0, pad_w, 0, pad_h), mode='reflect')

    def forward(self, x):
        h, w = x.shape[-2:]
        if self.spatial is not None:
            x = self._pad_to_window_multiple(x, self.window_sizes)
            x = self.spatial(x)[..., :h, :w]
        if self.channel is not None:
            x = self._pad_to_window_multiple(x, 8)
            x = self.channel(x)[..., :h, :w]
        x = self.gdfn(x)
        return x


class ConvNSNP(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, dilation=1, groups=1, bias=True, act_layer=nn.GELU):
        super().__init__()
        self.act = act_layer()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias)

    def forward(self, x):
        return self.conv(self.act(x))


class DynamicFreqFilter(nn.Module):
    def __init__(self, dim, wsize=8, num_groups=6):
        super().__init__()
        self.wsize = wsize
        self.num_groups = num_groups
        freq_bins = wsize // 2 + 1
        self.freq_bins = freq_bins
        self.filter_generator = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(dim, num_groups, kernel_size=1), nn.GELU(), nn.Conv2d(num_groups, num_groups * wsize * freq_bins * 2, kernel_size=1, groups=num_groups))

    def generate_filter(self, x_spatial, channels):
        batch = x_spatial.shape[0]
        ps = self.wsize
        filter_weights = self.filter_generator(x_spatial)
        filter_weights = filter_weights.view(batch, self.num_groups, ps, self.freq_bins, 2)
        filter_weights = filter_weights.repeat(1, channels // self.num_groups, 1, 1, 1)
        filter_complex = torch.view_as_complex(filter_weights.contiguous().view(batch, channels, ps, self.freq_bins, 2))
        return filter_complex

    def _expand_filter(self, filter_complex, batch_patches):
        batch = filter_complex.shape[0]
        patches_per_batch = batch_patches // batch
        if patches_per_batch > 1:
            return filter_complex.unsqueeze(1).expand(-1, patches_per_batch, -1, -1, -1).reshape(batch_patches, *filter_complex.shape[1:])
        return filter_complex

    def apply_filter(self, x_patch, filter_complex, pre_filter_fn=None):
        filter_expanded = self._expand_filter(filter_complex, x_patch.shape[0])
        x_freq = torch.fft.rfft2(x_patch, norm='ortho')
        if pre_filter_fn is not None:
            x_freq = pre_filter_fn(x_freq)
        x_freq = x_freq * filter_expanded
        return torch.fft.irfft2(x_freq, norm='ortho')


# FCFM
class FCFM(nn.Module):
    def __init__(self, dim, wsize=8):
        super().__init__()
        self.norm = LayerNorm2d(dim)
        self.proj_in = nn.Conv2d(dim, dim * 2, kernel_size=1)
        self.local = ConvNSNP(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.q_proj = nn.Conv2d(dim, dim, kernel_size=1)
        self.wsize = wsize
        self.proj_out = nn.Conv2d(dim, dim, kernel_size=1)
        self.dynamic_filter = DynamicFreqFilter(dim, wsize, num_groups=6)
        self.tca = TransposedChannelAttn(dim, num_heads=2)
        self.fusion = FreqAwareFusion(dim)

    def forward(self, x0):
        b, _, h, w = x0.shape
        x = self.norm(x0)
        hb, wb = h // self.wsize, w // self.wsize
        x1, x2 = self.proj_in(x).chunk(2, dim=1)
        filter_complex = self.dynamic_filter.generate_filter(x1, x1.shape[1])
        x1 = rearrange(x1, 'b c (h dh) (w dw)->(b h w) c dh dw', dh=self.wsize, dw=self.wsize)

        def q_transform(x_freq):
            return torch.complex(self.q_proj(x_freq.real), self.q_proj(x_freq.imag))

        x1 = self.dynamic_filter.apply_filter(x1, filter_complex, pre_filter_fn=q_transform)
        x1 = rearrange(x1, '(b h w) c dh dw->b c (h dh) (w dw)', b=b, h=hb, w=wb)
        local = x1 * self.local(x2)
        attn = self.tca(x0)
        x = self.fusion(local, attn)
        x = self.proj_out(x)
        return x + x0


class TransposedChannelAttn(nn.Module):
    def __init__(self, dim, num_heads=2):
        super().__init__()
        self.norm = LayerNorm2d(dim)
        self.num_heads = num_heads
        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1)
        self.q_conv = ConvNSNP(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.k_conv = ConvNSNP(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.v_conv = ConvNSNP(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.proj_out = nn.Conv2d(dim, dim, kernel_size=1)
        self.temperature = nn.Parameter(torch.ones(1, num_heads, 1, 1))

    def forward(self, x):
        h, w = x.shape[-2:]
        x_n = self.norm(x)
        qkv = self.qkv(x_n)
        q, k, v = qkv.chunk(3, dim=1)
        q = self.q_conv(q)
        k = self.k_conv(k)
        v = self.v_conv(v)
        q = rearrange(q, 'b (h d) x y -> b h d (x y)', h=self.num_heads)
        k = rearrange(k, 'b (h d) x y -> b h d (x y)', h=self.num_heads)
        v = rearrange(v, 'b (h d) x y -> b h d (x y)', h=self.num_heads)
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        attn = torch.softmax(torch.matmul(q, k.transpose(-1, -2)) * self.temperature, dim=-1)
        out = torch.matmul(attn, v)
        out = rearrange(out, 'b h d (x y) -> b (h d) x y', x=h, y=w)
        return self.proj_out(out)


# FSCM
class FSCM(nn.Module):
    def __init__(self, dim, heads=1, wsize=8, shift=False):
        super().__init__()
        adim = dim // 2
        self.norm = LayerNorm2d(dim)
        self.adim = adim
        self.qkv = nn.Conv2d(dim, 3 * adim, kernel_size=1)
        self.wsize = wsize
        self.scale = (adim // heads) ** -0.5
        self.shift = shift
        self.softmax = nn.Softmax(dim=-1)
        self.heads = heads
        self.proj_out = nn.Conv2d(adim, dim, kernel_size=1)
        self.dynamic_filter = DynamicFreqFilter(adim, wsize=wsize // 4, num_groups=6)
        self.fusion = FreqAwareFusion(adim)
        self.local = nn.Sequential(nn.Conv2d(dim, adim, kernel_size=1), ConvNSNP(adim, adim, kernel_size=3, padding=1, groups=adim))

    def forward(self, x0):
        b, _, h, w = x0.shape
        x = self.norm(x0)
        qkv = self.qkv(x)
        v1 = qkv[:, -self.adim:, :, :]
        ps = self.wsize // 4
        filter_complex = self.dynamic_filter.generate_filter(v1, self.adim)
        local = rearrange(v1, 'b c (h dh) (w dw)->(b h w) c dh dw', dh=ps, dw=ps)
        local = self.dynamic_filter.apply_filter(local, filter_complex)
        local = rearrange(local, '(b h w) c dh dw->b c (h dh) (w dw)', b=b, h=h // ps, w=w // ps)
        local = local * self.local(x)
        if self.shift:
            qkv = torch.roll(qkv, shifts=(-self.wsize // 2, -self.wsize // 2), dims=(2, 3))
        q, k, v = qkv.chunk(3, dim=1)
        q = rearrange(q, 'b (hed c) (h dh) (w dw)->(b h w) hed (dh dw) c', dh=self.wsize, dw=self.wsize, hed=self.heads)
        k = rearrange(k, 'b (hed c) (h dh) (w dw)->(b h w) hed (dh dw) c', dh=self.wsize, dw=self.wsize, hed=self.heads)
        v = rearrange(v, 'b (hed c) (h dh) (w dw)->(b h w) hed (dh dw) c', dh=self.wsize, dw=self.wsize, hed=self.heads)
        attn = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn = self.softmax(attn)
        y = torch.matmul(attn, v)
        y = rearrange(y, '(b h w) hed (dh dw) c->b (hed c) (h dh) (w dw)', h=h // self.wsize, w=w // self.wsize, dh=self.wsize, dw=self.wsize)
        if self.shift:
            y = torch.roll(y, shifts=(self.wsize // 2, self.wsize // 2), dims=(2, 3))
        y = self.proj_out(self.fusion(local, y))
        return y + x0


class FreqAwareFusion(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.freq_gate = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(dim, dim // 4, kernel_size=1), nn.GELU(), nn.Conv2d(dim // 4, dim, kernel_size=1), nn.Sigmoid())
        self.spatial_gate = nn.Sequential(nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim), nn.Sigmoid())

    def forward(self, xl, xh):
        x = xl + xh
        freq_w = self.freq_gate(x)
        spat_w = self.spatial_gate(x)
        out = freq_w * xl + spat_w * xh
        return out


# GDFN
class GDFN(nn.Module):
    def __init__(self, dim, ratio=2):
        super().__init__()
        self.norm = LayerNorm2d(dim)
        expand_dim = int(dim * ratio)
        self.proj_in = nn.Conv2d(dim, expand_dim, kernel_size=1)
        self.dw_conv = nn.Conv2d(expand_dim, expand_dim, kernel_size=3, padding=1, groups=expand_dim)
        self.proj_out = nn.Conv2d(dim, dim, kernel_size=1)

    def forward(self, x0):
        x = self.norm(x0)
        x = self.proj_in(x)
        x1, x2 = self.dw_conv(x).chunk(2, dim=1)
        x = F.gelu(x1) * x2
        x = self.proj_out(x)
        return x + x0


def _to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')


def _to_4d(x, h, w):
    return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)


class LayerNorm2d(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        h, w = x.shape[-2:]
        x = _to_3d(x)
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        x = (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias
        return _to_4d(x, h, w)


if __name__ == '__main__':
    net = FFET(up_scale=4, dim=60, groups=5, num=4)
    total = sum(p.numel() for p in net.parameters())
    print(f'Number of params: {total / 1e3:.2f}K')
