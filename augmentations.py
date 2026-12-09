import cv2
import albumentations as A

IMG_SIZE = 512

# "none": resize only
# "flip": horizontal + vertical flips (the original baseline)
# "geom": geometric augmentation only (the clean baseline for this project)
#
# Photometric / noise augmentation (brightness, blur, shadows, grain, ...) is
# deliberately NOT here. It is the experimental variable of the project and
# belongs in the noise pipeline, so the clean baseline stays uncontaminated.
AUG_CHOICES = ("none", "flip", "geom")


def build_transform(aug="none", train=False, seed=None):
    """Builds an Albumentations pipeline that is applied to image AND mask.

    Augmentation only runs when train=True. Validation and test always get the
    plain resize. Geometric steps run on the original-size image and the resize
    to IMG_SIZE comes last, so thin cracks are not blurred before they are
    rotated or scaled.

    Albumentations resizes and warps masks with nearest-neighbour by default,
    so masks stay strictly 0/1.
    """
    steps = []

    if train:
        if aug == "flip":
            steps += [
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
            ]
        elif aug == "geom":
            steps += [
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.Affine(
                    scale=(0.75, 1.25),
                    rotate=(-15, 15),
                    border_mode=cv2.BORDER_REFLECT_101,
                    p=0.5,
                ),
            ]
        elif aug != "none":
            raise ValueError(f"Unknown aug '{aug}'. Choose from {AUG_CHOICES}")

    steps.append(A.Resize(IMG_SIZE, IMG_SIZE))

    return A.Compose(steps, seed=seed)
