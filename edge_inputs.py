from PIL import Image
import torch
from torch import nn
from torchvision import transforms
from torchvision.transforms import functional as TF


class EdgeInput:
    def __init__(self, mode, root, size, mean, std, *, training, edge_root):
        self.mode = mode
        self.root = root
        self.size = size
        self.mean = mean
        self.std = std
        self.training = training
        self.edge_root = edge_root
        self.jitter = transforms.ColorJitter(0.2, 0.2, 0.2)

    def __call__(self, image, path):
        with Image.open(self.edge_root / path.relative_to(self.root)) as source:
            edge = source.convert("L")
        if self.training:
            top, left, height, width = transforms.RandomResizedCrop.get_params(
                image, (0.8, 1.0), (1.6, 1.95)
            )
            x_scale, y_scale = edge.width / image.width, edge.height / image.height
            roi = (left * x_scale, top * y_scale,
                   (left + width) * x_scale, (top + height) * y_scale)
            edge = edge.transform((self.size[1], self.size[0]), Image.Transform.EXTENT, roi,
                                  resample=Image.Resampling.BILINEAR)
            image = self.jitter(TF.resized_crop(image, top, left, height, width, self.size))
        else:
            image = TF.resize(image, self.size)
            edge = TF.resize(edge, self.size)
        if self.mode in ("canny", "hed"):
            return TF.normalize(TF.to_tensor(edge.convert("RGB")), self.mean, self.std)
        rgb = TF.normalize(TF.to_tensor(image), self.mean, self.std)
        return torch.cat((rgb, TF.to_tensor(edge)), dim=0)


def add_edge_channel(model):
    original = model.backbone[0]
    with torch.random.fork_rng(devices=[]):
        four = nn.Conv2d(4, original.out_channels, original.kernel_size, stride=original.stride,
                         padding=original.padding, bias=False)
    with torch.no_grad():
        four.weight[:, :3].copy_(original.weight)
        four.weight[:, 3:4].copy_(original.weight.mean(dim=1, keepdim=True))
    model.backbone[0] = four
    return model
