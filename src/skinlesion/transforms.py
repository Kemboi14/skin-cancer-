"""Image preprocessing / augmentation pipelines."""

from torchvision import transforms as T

from skinlesion.constants import IMAGENET_MEAN, IMAGENET_STD


def build_transforms(train: bool, image_size: int = 224) -> T.Compose:
    """Return the transform for training (with augmentation) or evaluation.

    Dermoscopic images have no canonical orientation, so flips and 90-degree-ish
    rotations are label preserving. Colour jitter is kept mild: colour is a
    diagnostic cue and aggressive jitter can destroy it.
    """
    normalize = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    if train:
        return T.Compose(
            [
                T.RandomResizedCrop(image_size, scale=(0.6, 1.0), ratio=(0.8, 1.25)),
                T.RandomHorizontalFlip(),
                T.RandomVerticalFlip(),
                T.RandomRotation(30),
                T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1, hue=0.02),
                T.ToTensor(),
                normalize,
            ]
        )
    resize = int(round(image_size / 0.875))
    return T.Compose(
        [
            T.Resize(resize),
            T.CenterCrop(image_size),
            T.ToTensor(),
            normalize,
        ]
    )
