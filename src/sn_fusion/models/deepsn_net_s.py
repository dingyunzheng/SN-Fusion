import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class LearnableEdgeConv(nn.Module):
    """Edge extraction convolution with optional learnable or fixed kernels."""

    def __init__(self, in_channels, kernel_type="x", learnable=True):
        super().__init__()
        self.learnable = learnable

        if learnable:
            self.depthwise = nn.Conv2d(
                in_channels=in_channels,
                out_channels=in_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                groups=in_channels,
                bias=False,
            )
            self._init_weights(kernel_type)
            self.conv1x1 = nn.Conv2d(
                in_channels=in_channels,
                out_channels=in_channels,
                kernel_size=1,
                stride=1,
                padding=0,
            )
        else:
            self.register_buffer(
                "fixed_kernel", self._get_fixed_kernel(kernel_type, in_channels)
            )

    @staticmethod
    def _build_kernel(kernel_type):
        if kernel_type == "x":
            return torch.tensor(
                [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32
            )
        elif kernel_type == "y":
            return torch.tensor(
                [[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32
            )
        elif kernel_type == "l":
            return torch.tensor(
                [[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32
            )
        raise ValueError(f"Unsupported kernel_type: {kernel_type}")

    def _get_fixed_kernel(self, kernel_type, in_channels):
        kernel = self._build_kernel(kernel_type)
        return kernel.view(1, 1, 3, 3).repeat(in_channels, 1, 1, 1)

    def _init_weights(self, kernel_type):
        kernel = self._build_kernel(kernel_type)
        kernel = kernel.view(1, 1, 3, 3).repeat(self.depthwise.in_channels, 1, 1, 1)
        self.depthwise.weight.data = kernel

    def forward(self, x):
        if self.learnable:
            y = self.conv1x1(x)
            y = self.depthwise(x)
        else:
            y = F.conv2d(x, self.fixed_kernel, padding=1, groups=x.size(1))
        return y


class SFM(nn.Module):
    """Spatial-frequency edge aggregation module."""

    def __init__(self, channels, scale_factor=2, use_learnable_edge=True):
        super().__init__()
        self.in_channels = channels
        self.out_channels = channels
        self.conv1x1 = nn.Conv2d(
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
        )
        self.conv3x3 = nn.Conv2d(
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            kernel_size=3,
            padding=1,
        )
        self.edge_x = LearnableEdgeConv(
            self.out_channels, kernel_type="x", learnable=use_learnable_edge
        )
        self.edge_y = LearnableEdgeConv(
            self.out_channels, kernel_type="y", learnable=use_learnable_edge
        )
        self.edge_conv = nn.Conv2d(
            in_channels=self.in_channels * 2,
            out_channels=self.out_channels,
            kernel_size=3,
            padding=1,
        )
        self.upsample = nn.Upsample(
            scale_factor=scale_factor, mode="bilinear", align_corners=True
        )
        self.post_aggre_norm = nn.LayerNorm(self.out_channels)

    def forward(self, x):
        y1 = self.conv3x3(x)
        y2 = self.conv1x1(x)
        y2 = self.conv3x3(y2)
        edge_x = self.edge_x(x)
        edge_y = self.edge_y(x)
        edge = torch.cat([edge_x, edge_y], dim=1)
        edge = self.edge_conv(edge)
        aggregated = y1 + y2 + edge + x
        aggregated = aggregated.permute(0, 2, 3, 1)
        aggregated = self.post_aggre_norm(aggregated)
        aggregated = aggregated.permute(0, 3, 1, 2).contiguous()
        return aggregated


class LEM(nn.Module):
    """Local edge enhancement module."""

    def __init__(self, channels, depth_multiplier=2, use_learnable_edge=True):
        super().__init__()
        self.depth_multiplier = depth_multiplier
        self.in_channels = channels
        self.out_channels = channels
        self.conv3x3 = nn.Conv2d(
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            kernel_size=3,
            padding=1,
        )
        self.conv1x1 = nn.Conv2d(
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
        )
        self.edge_l = LearnableEdgeConv(
            self.out_channels, kernel_type="l", learnable=use_learnable_edge
        )
        self.post_enhance_norm = nn.LayerNorm(self.out_channels)

    def forward(self, x):
        y1 = self.conv3x3(x)
        y2 = self.conv1x1(x)
        y2 = self.conv3x3(y2)
        y3 = self.edge_l(x)
        y = y1 + y2 + y3 + x
        y = y.permute(0, 2, 3, 1)
        y = self.post_enhance_norm(y)
        y = y.permute(0, 3, 1, 2).contiguous()
        return y


class Channle_attention(nn.Module):
    def __init__(self, in_channel, r=3):
        super().__init__()
        self.ca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(
                in_channels=in_channel,
                out_channels=in_channel // r,
                kernel_size=1,
                padding=0,
                stride=1,
                groups=1,
                bias=True,
            ),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                in_channels=in_channel // r,
                out_channels=in_channel,
                kernel_size=1,
                padding=0,
                stride=1,
                groups=1,
                bias=True,
            ),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.ca(x)


class Basic_block(nn.Module):
    def __init__(
        self,
        in_channel,
        ratio_spatial,
        ratio_freq,
        use_edge_enhance=False,
        use_learnable_edge=True,
        use_sfm=True,
        use_lem=True,
    ):
        super().__init__()
        self.use_edge_enhance = use_edge_enhance
        self.use_sfm = use_sfm
        self.use_lem = use_lem

        self.ca = Channle_attention(in_channel)

        if use_edge_enhance:
            if use_lem:
                self.lem = LEM(in_channel, use_learnable_edge=use_learnable_edge)
            if use_sfm:
                self.sfm = SFM(in_channel, use_learnable_edge=use_learnable_edge)

        self.conv1 = nn.Conv2d(
            in_channels=in_channel,
            out_channels=in_channel * ratio_spatial,
            kernel_size=3,
            padding="same",
            stride=1,
            groups=1,
            bias=False,
        )
        self.conv2 = nn.Conv2d(
            in_channels=in_channel * ratio_spatial,
            out_channels=in_channel,
            kernel_size=3,
            padding="same",
            stride=1,
            groups=1,
            bias=False,
        )
        self.relu = nn.ReLU()
        self.norm = nn.BatchNorm2d(in_channel)
        self.tanh = nn.Tanh()
        self.w1 = nn.Parameter(
            torch.Tensor(2, in_channel, in_channel * ratio_freq), requires_grad=True
        )
        self.w2 = nn.Parameter(
            torch.Tensor(2, in_channel * ratio_freq, in_channel), requires_grad=True
        )
        nn.init.kaiming_uniform_(self.w1)
        nn.init.kaiming_uniform_(self.w2)

    def forward(self, x):
        y1 = self.ca(x)
        y1 = self.conv1(y1)
        y1 = self.relu(y1)
        y1 = self.conv2(y1)
        y1_max = torch.max(y1, dim=1, keepdim=True)[0]
        y1_max = torch.max(y1_max, torch.ones_like(y1_max))

        y2 = self.norm(x)
        y2 = torch.fft.rfft2(y2, norm="backward")
        y2 = y2.permute(0, 2, 3, 1)
        y2 = torch.matmul(y2, torch.complex(self.w1[0], self.w1[1]))
        y2 = torch.complex(self.relu(y2.real), self.relu(y2.imag))
        y2 = torch.matmul(y2, torch.complex(self.w2[0], self.w2[1]))
        y2 = y2.permute(0, 3, 1, 2)
        y2 = torch.fft.irfft2(y2, norm="backward")
        y2 = y1_max * self.tanh(y2 / y1_max)

        combined = y1 + y2

        if self.use_edge_enhance:
            y3 = 0
            if self.use_lem:
                y3 = y3 + self.lem(x)
            if self.use_sfm:
                if self.use_lem:
                    y3 = self.sfm(y3)
                else:
                    y3 = self.sfm(x)
            combined = combined + y3

        return combined


class Auxiliary_variable_module(nn.Module):
    def __init__(
        self,
        in_channel,
        ratio_spatial,
        ratio_freq,
        coefficient,
        use_edge_enhance=False,
        use_learnable_edge=True,
        use_sfm=True,
        use_lem=True,
    ):
        super().__init__()
        self.basic_block = Basic_block(
            in_channel,
            ratio_spatial,
            ratio_freq,
            use_edge_enhance,
            use_learnable_edge,
            use_sfm,
            use_lem,
        )
        self.deri_1 = derivate(in_channel, coefficient)
        self.deri_2 = derivate(in_channel, coefficient)

    def forward(self, x, mid):
        x = self.basic_block(x)
        x = x + mid
        out = self.deri_1(x)
        x = self.deri_2(x)
        return out, x


class derivate(nn.Module):
    def __init__(self, in_channel, coefficient=2):
        super().__init__()
        self.dconv1 = nn.Conv2d(
            in_channels=in_channel,
            out_channels=in_channel * coefficient,
            kernel_size=1,
            padding=0,
            stride=1,
            groups=1,
            bias=True,
        )
        self.dconv2 = nn.Conv2d(
            in_channels=in_channel * coefficient,
            out_channels=in_channel,
            kernel_size=1,
            padding=0,
            stride=1,
            groups=1,
            bias=True,
        )
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.dconv1(x)
        x = self.relu(x)
        x = self.dconv2(x)
        return x


class Image_update(nn.Module):
    def __init__(
        self,
        in_channel,
        ratio_spatial,
        ratio_freq,
        coefficient,
        repeat,
        use_edge_enhance=False,
        use_learnable_edge=True,
        use_sfm=True,
        use_lem=True,
    ):
        super().__init__()
        self.repeat = repeat
        self.auxiliary_variable = Auxiliary_variable_module(
            in_channel,
            ratio_spatial,
            ratio_freq,
            coefficient,
            use_edge_enhance,
            use_learnable_edge,
            use_sfm,
            use_lem,
        )
        self.basic_block1 = Basic_block(
            in_channel,
            ratio_spatial,
            ratio_freq,
            use_edge_enhance,
            use_learnable_edge,
            use_sfm,
            use_lem,
        )
        self.basic_block2 = Basic_block(
            in_channel,
            ratio_spatial,
            ratio_freq,
            use_edge_enhance,
            use_learnable_edge,
            use_sfm,
            use_lem,
        )
        self.basic_block3 = Basic_block(
            in_channel,
            ratio_spatial,
            ratio_freq,
            use_edge_enhance,
            use_learnable_edge,
            use_sfm,
            use_lem,
        )
        self.basic_block4 = Basic_block(
            in_channel,
            ratio_spatial,
            ratio_freq,
            use_edge_enhance,
            use_learnable_edge,
            use_sfm,
            use_lem,
        )
        self.eta = nn.Parameter(torch.full([self.repeat], 0.01), requires_grad=True)

    def forward(self, x, z, mid):
        for i in range(self.repeat):
            au, sd = self.auxiliary_variable(x, mid)
            hx = x
            f = self.basic_block1(x)
            f = f + mid + au
            f = self.basic_block2(f)
            f = hx - z + f
            hf = f
            f = self.basic_block3(f)
            f = f * (1 - sd)
            f = self.basic_block4(f)
            v = hf + f
            x = x - self.eta[i] * v
        return x


class Multiplier_update(nn.Module):
    def __init__(
        self,
        in_channel,
        ratio_spatial,
        ratio_freq,
        coefficient,
        use_edge_enhance=False,
        use_learnable_edge=True,
        use_sfm=True,
        use_lem=True,
    ):
        super().__init__()
        self.basic_block = Basic_block(
            in_channel,
            ratio_spatial,
            ratio_freq,
            use_edge_enhance,
            use_learnable_edge,
            use_sfm,
            use_lem,
        )
        self.auxiliary_variable = Auxiliary_variable_module(
            in_channel,
            ratio_spatial,
            ratio_freq,
            coefficient,
            use_edge_enhance,
            use_learnable_edge,
            use_sfm,
            use_lem,
        )

    def forward(self, x, mid):
        au = self.auxiliary_variable(x, mid)[0]
        x = self.basic_block(x)
        out = mid + x - au
        return out


class newton(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.ratio_spatial = args["ratio_spatial"]
        self.ratio_freq = args["ratio_freq"]
        self.depth = args["depth"]
        self.repeat = args["repeat"]
        self.downsampling_ratio = args["downsampling_ratio"]
        self.coefficient = args["coefficient"]

        self.use_edge_enhance = args.get("use_edge_enhance", True)
        self.use_learnable_edge = args.get("use_learnable_edge", True)
        self.use_sfm = args.get("use_sfm", True)
        self.use_lem = args.get("use_lem", True)

        self.in_channel = args["in_channel"]
        self.in_channel_origin = args["in_channel"]

        self.conv_init = nn.Conv2d(
            in_channels=self.in_channel,
            out_channels=self.in_channel,
            kernel_size=1,
            padding=0,
            stride=1,
            groups=1,
            bias=False,
        )
        self.output_conv = nn.Conv2d(
            in_channels=self.in_channel_origin,
            out_channels=3,
            kernel_size=1,
            padding=0,
            stride=1,
            groups=1,
            bias=False,
        )

        self.image_update_list = nn.ModuleList(
            [
                Image_update(
                    self.in_channel,
                    self.ratio_spatial,
                    self.ratio_freq,
                    self.coefficient,
                    self.repeat,
                    self.use_edge_enhance,
                    self.use_learnable_edge,
                    self.use_sfm,
                    self.use_lem,
                )
                for _ in range(self.depth)
            ]
        )
        self.multiplier_update_list = nn.ModuleList(
            [
                Multiplier_update(
                    self.in_channel,
                    self.ratio_spatial,
                    self.ratio_freq,
                    self.coefficient,
                    self.use_edge_enhance,
                    self.use_learnable_edge,
                    self.use_sfm,
                    self.use_lem,
                )
                for _ in range(self.depth - 1)
            ]
        )

    def initialization(self, z):
        x = z
        mid = self.conv_init(z) + z
        return x, mid

    def equalization(self, x):
        h = x.shape[2]
        x = rearrange(x, "b c h w -> b c (h w)")
        x = F.normalize(x, dim=-1)
        x = rearrange(x, "b c (h w) -> b c h w", h=h, w=h)
        return x

    def forward(self, z):
        dz = z
        x, mid = self.initialization(dz)
        for i in range(self.depth - 1):
            x = self.image_update_list[i](x, dz, mid)
            mid = self.multiplier_update_list[i](x, mid)
        x = self.image_update_list[i](x, dz, mid)
        x = x + z
        x = self.output_conv(x)
        return x
