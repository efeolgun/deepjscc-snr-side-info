"""PSNR and SSIM per image, in torch, for images in [0, 1]. LPIPS is loaded lazily."""
import torch
import torch.nn.functional as F


def psnr(x_hat, x):
    mse = (x_hat.clamp(0, 1) - x).pow(2).flatten(1).mean(1)
    return 10 * torch.log10(1.0 / mse.clamp_min(1e-10))


def _gauss(size=11, sigma=1.5, device="cpu"):
    t = torch.arange(size, device=device, dtype=torch.float32) - size // 2
    g = torch.exp(-t ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]


def ssim(x_hat, x):
    """Standard SSIM (Wang et al. 2004): 11x11 Gaussian window, sigma 1.5, per channel, mean over pixels
    and channels. 'Valid' filtering, as in skimage with gaussian_weights=True."""
    x_hat = x_hat.clamp(0, 1)
    C = x.size(1)
    w = _gauss(device=x.device).expand(C, 1, 11, 11)
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mu_x = F.conv2d(x, w, groups=C)
    mu_y = F.conv2d(x_hat, w, groups=C)
    sxx = F.conv2d(x * x, w, groups=C) - mu_x ** 2
    syy = F.conv2d(x_hat * x_hat, w, groups=C) - mu_y ** 2
    sxy = F.conv2d(x * x_hat, w, groups=C) - mu_x * mu_y
    s = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sxx + syy + c2))
    return s.flatten(1).mean(1)


_lpips = None


def lpips(x_hat, x):
    """LPIPS (AlexNet). Inputs in [0, 1]. On 32x32 images AlexNet's feature maps are tiny,
    so treat CIFAR-10 LPIPS with care; it is more meaningful on Kodak."""
    global _lpips
    if _lpips is None:
        import lpips as lp
        _lpips = lp.LPIPS(net="alex", verbose=False).to(x.device).eval()
    with torch.no_grad():
        return _lpips(x_hat.clamp(0, 1) * 2 - 1, x * 2 - 1).flatten()
