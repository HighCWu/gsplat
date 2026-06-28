import math
import os
import time
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import torch
import tyro
from PIL import Image
from torch import Tensor, optim

# Import the new rasterization function for ImageGS
from gsplat.rendering import rasterization_image_gs


class SimpleTrainer2D:
    """Trains random 2D gaussians to fit an image."""

    def __init__(
        self,
        gt_image: Tensor,
        num_points: int = 2000,
    ):
        self.device = torch.device("cuda:0")
        self.gt_image = gt_image.to(device=self.device)
        self.num_points = num_points
        self.H, self.W = gt_image.shape[0], gt_image.shape[1]

        self._init_gaussians()

    def _init_gaussians(self):
        """Random 2D gaussians"""
        
        # Initialize means in NDC space [-1, 1]
        self.means = (torch.rand(self.num_points, 2, device=self.device) * 2 - 1)
        
        # Initialize scales
        self.scales = torch.rand(self.num_points, 2, device=self.device) * 0.1
        
        # Initialize rotations (thetas)
        self.thetas = torch.randn(self.num_points, device=self.device)
        
        # Initialize colors
        d = 3 # RGB
        self.rgbs = torch.rand(self.num_points, d, device=self.device)

        # Initialize opacities
        self.opacities = torch.ones((self.num_points), device=self.device)

        # Background color
        self.background = torch.zeros(d, device=self.device)

        # Set requires_grad
        self.means.requires_grad = True
        self.scales.requires_grad = True
        self.thetas.requires_grad = True
        self.rgbs.requires_grad = True
        self.opacities.requires_grad = True

    def train(
        self,
        iterations: int = 1000,
        lr: float = 0.01,
        save_imgs: bool = False,
        blend_mode: Literal["linear", "alpha"] = "linear",
    ):
        optimizer = optim.Adam(
            [self.rgbs, self.means, self.scales, self.thetas, self.opacities], lr
        )
        mse_loss = torch.nn.MSELoss()
        frames = []
        times = [0] * 2  # rasterization, backward

        for iter in range(iterations):
            start = time.time()
            
            # The nn.Parameter for thetas can be used directly.
            # Scales and opacities are passed through exp and sigmoid respectively to ensure positivity.
            
            # Note: For linear blending, we get renders. For alpha blending, we get (renders, alphas)
            raster_out = rasterization_image_gs(
                self.means,
                torch.sigmoid(self.rgbs),
                torch.sigmoid(self.opacities),
                self.W,
                self.H,
                thetas=self.thetas,
                scales=torch.exp(self.scales),
                backgrounds=self.background,
                blend_mode=blend_mode,
            )
            
            renders, alphas, meta = raster_out
            out_img = renders
            
            torch.cuda.synchronize()
            times[0] += time.time() - start
            
            loss = mse_loss(out_img, self.gt_image)
            
            optimizer.zero_grad()
            start = time.time()
            loss.backward()
            torch.cuda.synchronize()
            times[1] += time.time() - start
            optimizer.step()
            
            print(f"Iteration {iter + 1}/{iterations}, Loss: {loss.item()}")

            if save_imgs and iter % 5 == 0:
                # Add batch dimension to image for saving if it's not there
                save_img = out_img.detach().cpu().numpy()
                frames.append((save_img * 255).clip(0, 255).astype(np.uint8))

        if save_imgs:
            frames = [Image.fromarray(frame) for frame in frames]
            out_dir = Path("./results/image_gs")
            out_dir.mkdir(parents=True, exist_ok=True)
            frames[0].save(
                out_dir / f"training_{blend_mode}.gif",
                save_all=True,
                append_images=frames[1:],
                optimize=False,
                duration=50,
                loop=0,
            )
        
        print(f"Total(s):\nRasterization: {times[0]:.3f}, Backward: {times[1]:.3f}")
        print(
            f"Per step(s):\nRasterization: {times[0]/iterations:.5f}, Backward: {times[1]/iterations:.5f}"
        )


def image_path_to_tensor(image_path: Path):
    import torchvision.transforms as transforms

    img = Image.open(image_path)
    # Resize to a consistent size for fair comparison if needed
    # img = img.resize((256, 256)) 
    transform = transforms.ToTensor()
    img_tensor = transform(img).permute(1, 2, 0)[..., :3]
    return img_tensor


def main(
    height: int = 256,
    width: int = 256,
    num_points: int = 20000,
    save_imgs: bool = True,
    img_path: Optional[Path] = None,
    iterations: int = 1000,
    lr: float = 0.005,
    blend_mode: Literal["linear", "alpha"] = "linear",
) -> None:
    """Main function."""
    if img_path:
        gt_image = image_path_to_tensor(img_path)
    else:
        gt_image = torch.ones((height, width, 3))
        # make top left and bottom right red, blue
        gt_image[: height // 2, : width // 2, :] = torch.tensor([1.0, 0.0, 0.0])
        gt_image[height // 2 :, width // 2 :, :] = torch.tensor([0.0, 0.0, 1.0])

    trainer = SimpleTrainer2D(gt_image=gt_image, num_points=num_points)
    trainer.train(
        iterations=iterations,
        lr=lr,
        save_imgs=save_imgs,
        blend_mode=blend_mode,
    )


if __name__ == "__main__":
    tyro.cli(main)
