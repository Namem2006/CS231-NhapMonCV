"""M1: PlainConvUNet, the U-Net of nnU-Net v2 (reference network). Encoder 32-64-128-256-320-320."""

import torch.nn as nn


class NNUNet3D(nn.Module):
    def __init__(self, in_channels=2, features=(32, 64, 128, 256, 320, 320)):
        super().__init__()
        from dynamic_network_architectures.architectures.unet import PlainConvUNet

        stages = len(features)
        self.network = PlainConvUNet(
            input_channels=in_channels, n_stages=stages, features_per_stage=list(features),
            conv_op=nn.Conv3d, kernel_sizes=[(3, 3, 3)] * stages,
            strides=[(1, 1, 1)] + [(2, 2, 2)] * (stages - 1),
            n_conv_per_stage=2, num_classes=1, n_conv_per_stage_decoder=2,
            conv_bias=True, norm_op=nn.InstanceNorm3d,
            norm_op_kwargs={"eps": 1e-5, "affine": True}, dropout_op=None,
            nonlin=nn.LeakyReLU, nonlin_kwargs={"negative_slope": 0.01, "inplace": True},
            deep_supervision=False,
        )
        self.network.apply(PlainConvUNet.initialize)

    def forward(self, x):
        return self.network(x)
