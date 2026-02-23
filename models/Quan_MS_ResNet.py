import torch
import torch.nn as nn
import torch.nn.functional as F
from quantization import *

# Quantized MS-ResNet: Quantized Spiking ResNet (Student model)

thresh = 0.5  # neuronal threshold
lens = 0.5  # hyper-parameters of approximate function
decay = 0.25  # decay constants
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Quan_ActFun(torch.autograd.Function):
    """Approximate firing function with rectangular surrogate gradient."""

    @staticmethod
    def forward(ctx, input):
        ctx.save_for_backward(input)
        return input.gt(thresh).float()

    @staticmethod
    def backward(ctx, grad_output):
        input, = ctx.saved_tensors
        grad_input = grad_output.clone()
        temp = abs(input - thresh) < lens
        temp = temp / (2 * lens)
        return grad_input * temp.float()


act_fun = Quan_ActFun.apply


class Quan_mem_update(nn.Module):
    """Quantized LIF membrane potential update."""

    def __init__(self, t_window, bits):
        super(Quan_mem_update, self).__init__()
        self.t_window = t_window
        self.bits = bits

    def forward(self, x):
        mem = torch.zeros_like(x[0]).to(device)
        spike = torch.zeros_like(x[0]).to(device)
        output = torch.zeros_like(x)
        mem_old = 0
        for i in range(self.t_window):
            if i >= 1:
                mem = w_q(mem_old * decay * (1 - spike.detach()), self.bits) + x[i]
            else:
                mem = w_q(x[i], self.bits)
            spike = act_fun(mem)
            mem_old = mem.clone()
            output[i] = spike
        return output

    def extract_mem(self, x):
        """Extract membrane potential trajectory for knowledge distillation."""
        mem = torch.zeros_like(x[0]).to(device)
        spike = torch.zeros_like(x[0]).to(device)
        output = torch.zeros_like(x)
        mem_kd = torch.zeros_like(x)
        mem_old = 0
        for i in range(self.t_window):
            if i >= 1:
                mem = w_q(mem_old * decay * (1 - spike.detach()), self.bits) + x[i]
            else:
                mem = x[i]
            mem_kd[i] = mem
            spike = act_fun(mem)
            mem_old = mem.clone()
            output[i] = spike
        return mem_kd, output


class Quan_batch_norm_2d(nn.Module):
    """Spatio-temporal Batch Normalization with quantized parameters."""

    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        super(Quan_batch_norm_2d, self).__init__()
        self.bn = Quan_BatchNorm3d1(num_features)

    def forward(self, input):
        y = input.transpose(0, 2).contiguous().transpose(0, 1).contiguous()
        y = self.bn(y)
        return y.contiguous().transpose(0, 1).contiguous().transpose(0, 2)


class Quan_batch_norm_2d1(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        super(Quan_batch_norm_2d1, self).__init__()
        self.bn = Quan_BatchNorm3d2(num_features)

    def forward(self, input):
        y = input.transpose(0, 2).contiguous().transpose(0, 1).contiguous()
        y = self.bn(y)
        return y.contiguous().transpose(0, 1).contiguous().transpose(0, 2)


class Quan_BatchNorm(nn.BatchNorm3d):
    """Quantized Batch Normalization (WAGEUBN-style, Eq. 4 in paper).
    BN parameters are always quantized to 8-bit.
    """

    def __init__(self, num_features, eps=1e-5, momentum=0.1,
                 affine=True, track_running_stats=True):
        super(Quan_BatchNorm, self).__init__(
            num_features, eps, momentum, affine, track_running_stats)

    def forward(self, input):
        self._check_input_dim(input)

        exponential_average_factor = 0.0

        if self.training and self.track_running_stats:
            if self.num_batches_tracked is not None:
                self.num_batches_tracked += 1
                if self.momentum is None:
                    exponential_average_factor = 1.0 / float(self.num_batches_tracked)
                else:
                    exponential_average_factor = self.momentum

        if self.training:
            mean = input.mean([0, 2, 3, 4])
            var = input.var([0, 2, 3, 4], unbiased=False)
            n = input.numel() / input.size(1)
            with torch.no_grad():
                self.running_mean = exponential_average_factor * mean \
                    + (1 - exponential_average_factor) * self.running_mean
                self.running_var = exponential_average_factor * var * n / (n - 1) \
                    + (1 - exponential_average_factor) * self.running_var
        else:
            mean = self.running_mean
            var = self.running_var

        weight = quantizeBN(self.weight)
        bias = quantizeBN(self.bias)
        input = (input - mean[None, :, None, None, None]) / (torch.sqrt(var[None, :, None, None, None] + self.eps))
        if self.affine:
            input = input * weight[None, :, None, None, None] + bias[None, :, None, None, None]

        return input


class Quan_BatchNorm3d1(Quan_BatchNorm):
    def reset_parameters(self):
        self.reset_running_stats()
        if self.affine:
            nn.init.constant_(self.weight, thresh)
            nn.init.zeros_(self.bias)


class Quan_BatchNorm3d2(Quan_BatchNorm):
    def reset_parameters(self):
        self.reset_running_stats()
        if self.affine:
            nn.init.constant_(self.weight, 0.2 * thresh)
            nn.init.zeros_(self.bias)


class Snn_Quan_Conv2d(nn.Conv2d):
    def __init__(self, in_channels, out_channels, t_window, kernel_size, bits, stride=1,
                 padding=0, dilation=1, groups=1,
                 bias=True, padding_mode='zeros', marker='b'):
        super(Snn_Quan_Conv2d, self).__init__(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias, padding_mode)
        self.marker = marker
        self.t_window = t_window
        self.bits = bits

    def forward(self, input):
        weight = w_q(self.weight, self.bits)
        h = (input.size()[3] - self.kernel_size[0] + 2 * self.padding[0]) // self.stride[0] + 1
        w = (input.size()[4] - self.kernel_size[0] + 2 * self.padding[0]) // self.stride[0] + 1
        c1 = torch.zeros(self.t_window, input.size()[1], self.out_channels, h, w, device=input.device)
        for i in range(self.t_window):
            c1[i] = F.conv2d(input[i], weight, self.bias, self.stride, self.padding, self.dilation, self.groups)
        return c1


class Quan_BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, t_window, bits, stride=1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.t_window = t_window

        self.residual_function = nn.Sequential(
            Snn_Quan_Conv2d(in_channels, out_channels, t_window, kernel_size=3, bits=bits, stride=stride, padding=1, bias=False),
            Quan_batch_norm_2d(out_channels),
            Quan_mem_update(t_window, bits),
            Snn_Quan_Conv2d(out_channels, out_channels, t_window, kernel_size=3, bits=bits, padding=1, bias=False),
            Quan_batch_norm_2d1(out_channels),
        )

        if in_channels == out_channels:
            self.residual_function = nn.Sequential(
                Quan_mem_update(t_window, bits),
                Snn_Quan_Conv2d(in_channels, out_channels, t_window, kernel_size=3, bits=bits, stride=stride, padding=1, bias=False),
                Quan_batch_norm_2d(out_channels),
                Quan_mem_update(t_window, bits),
                Snn_Quan_Conv2d(out_channels, out_channels, t_window, kernel_size=3, bits=bits, padding=1, bias=False),
                Quan_batch_norm_2d1(out_channels),
            )

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                Snn_Quan_Conv2d(in_channels, out_channels, t_window, kernel_size=1, bits=bits, stride=stride, bias=False),
                Quan_batch_norm_2d(out_channels),
            )

    def forward(self, x):
        return self.residual_function(x) + self.shortcut(x)


class Quan_ResNet_CIFAR(nn.Module):
    def __init__(self, block, num_block, args, t_window, num_classes):
        super().__init__()
        self.t_window = t_window
        self.args = args
        self.bits = args.bits
        nChannels = [64, 64, 128, 256, 512]
        self.in_channels = nChannels[0]
        data_channel = 2 if args.data == "ncaltech101" else 3
        self.conv1 = nn.Sequential(
            Snn_Quan_Conv2d(data_channel, nChannels[0], t_window, kernel_size=3, bits=self.bits, padding=1, bias=False),
            Quan_batch_norm_2d(nChannels[0]))
        self.mem_update = Quan_mem_update(t_window, self.bits)
        self.stage1 = self._make_layer(block, nChannels[1], num_block[0], t_window, 1)
        self.stage2 = self._make_layer(block, nChannels[2], num_block[1], t_window, 2)
        self.stage3 = self._make_layer(block, nChannels[3], num_block[2], t_window, 2)
        self.stage4 = self._make_layer(block, nChannels[4], num_block[3], t_window, 2)
        self.fc = nn.Linear(nChannels[4], num_classes, bias=False)

    def _make_layer(self, block, out_channels, num_blocks, t_window, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_channels, out_channels, t_window, self.bits, stride))
            self.in_channels = out_channels
        return nn.Sequential(*layers)

    def forward(self, x):
        if self.args.data == "ncaltech101":
            input = x
        else:
            input = torch.zeros(self.t_window, x.size()[0], 3, x.size()[2], x.size()[3], device=device)
            for i in range(self.t_window):
                input[i] = x
        output = self.conv1(input)
        output = self.stage1(output)
        output = self.mem_update(output)
        output = self.stage2(output)
        output = self.mem_update(output)
        output = self.stage3(output)
        output = self.mem_update(output)
        output = self.stage4(output)
        output = self.mem_update(output)
        output = F.adaptive_avg_pool3d(output, (None, 1, 1))
        output = output.view(output.size()[0], output.size()[1], -1)
        output = output.sum(dim=0) / output.size()[0]
        output = self.fc(output)
        return output

    def extract_feature(self, x):
        """Extract group-wise membrane potentials for distillation (Fig. 5a)."""
        if self.args.data == "ncaltech101":
            input = x
        else:
            input = torch.zeros(self.t_window, x.size()[0], 3, x.size()[2], x.size()[3], device=device)
            for i in range(self.t_window):
                input[i] = x
        output = self.conv1(input)
        output = self.stage1(output)
        feat1, output1 = self.mem_update.extract_mem(output)
        output = self.stage2(output1)
        feat2, output2 = self.mem_update.extract_mem(output)
        output = self.stage3(output2)
        feat3, output3 = self.mem_update.extract_mem(output)
        output = self.stage4(output3)
        feat4, output4 = self.mem_update.extract_mem(output)
        output = F.adaptive_avg_pool3d(output4, (None, 1, 1))
        output = output.view(output.size()[0], output.size()[1], -1)
        output = output.sum(dim=0) / output.size()[0]
        output = self.fc(output)

        return [feat1, feat2, feat3, feat4], [output1, output2, output3, output4], output


def qresnet18(args, t_window, num_class):
    return Quan_ResNet_CIFAR(Quan_BasicBlock, [2, 2, 2, 2], args, t_window, num_class)


def qresnet34(args, t_window, num_class):
    return Quan_ResNet_CIFAR(Quan_BasicBlock, [3, 4, 6, 3], args, t_window, num_class)
