from torchvision import transforms
import torch

_MEAN = [0.485,0.456,0.406]
_STD  = [0.229,0.224,0.225]

def make_transforms(train: bool = True, tta: int = 0):
    if train:
        return transforms.Compose([
            transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.RandomResizedCrop(224, scale=(0.8, 1.0), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(_MEAN,_STD),
        ])

    base = transforms.Compose([transforms.ToTensor(), transforms.Normalize(_MEAN,_STD)])
    if tta == 0:
        return transforms.Compose([
            transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
            base,
        ])
    if tta == 5:
        return transforms.Compose([
            transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.FiveCrop(224),
            transforms.Lambda(lambda crops: torch.stack([base(c) for c in crops], dim=0)),  # [5,3,224,224]
        ])
    if tta == 10:
        return transforms.Compose([
            transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.TenCrop(224),
            transforms.Lambda(lambda crops: torch.stack([base(c) for c in crops], dim=0)),  # [10,3,224,224]
        ])
    raise ValueError("tta must be 0/5/10")
