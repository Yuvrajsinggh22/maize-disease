import torch
import torch.nn as nn

class ResidualBlock(nn.Module):
    """
    Residual Block with instance normalization.
    This block helps in preserving the original image features while allowing deep networks to be trained.
    """
    def __init__(self, in_features):
        super(ResidualBlock, self).__init__()
        
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_features, in_features, kernel_size=3, padding=0, bias=False),
            nn.InstanceNorm2d(in_features, affine=True, track_running_stats=True),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_features, in_features, kernel_size=3, padding=0, bias=False),
            nn.InstanceNorm2d(in_features, affine=True, track_running_stats=True)
        )

    def forward(self, x):
        return x + self.block(x)


class Generator(nn.Module):
    """
    C3GAN Generator Architecture.
    Based on the CycleGAN / StarGAN framework, this generator transforms an image from one domain
    to another, conditioned on a target class label.
    """
    def __init__(self, img_channels=3, num_classes=4, num_residual_blocks=6, base_filters=64):
        super(Generator, self).__init__()
        
        # Initial Convolution Block
        # We concatenate the one-hot target class vector (spatially replicated) to the input image.
        # Therefore, input channels = img_channels + num_classes
        self.initial_block = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(img_channels + num_classes, base_filters, kernel_size=7, stride=1, padding=0, bias=False),
            nn.InstanceNorm2d(base_filters, affine=True, track_running_stats=True),
            nn.ReLU(inplace=True)
        )

        # Downsampling Blocks
        # Progressively extract higher-level features and reduce spatial resolution
        curr_dim = base_filters
        down_blocks = []
        for _ in range(2):
            down_blocks += [
                nn.Conv2d(curr_dim, curr_dim * 2, kernel_size=4, stride=2, padding=1, bias=False),
                nn.InstanceNorm2d(curr_dim * 2, affine=True, track_running_stats=True),
                nn.ReLU(inplace=True)
            ]
            curr_dim *= 2
        self.downsampling = nn.Sequential(*down_blocks)

        # Residual Blocks
        # Learn the complex transformations for style transfer (healthy to diseased, etc.)
        res_blocks = []
        for _ in range(num_residual_blocks):
            res_blocks.append(ResidualBlock(curr_dim))
        self.residual_blocks = nn.Sequential(*res_blocks)

        # Upsampling Blocks
        # Reconstruct the spatial resolution of the image
        up_blocks = []
        for _ in range(2):
            up_blocks += [
                nn.ConvTranspose2d(curr_dim, curr_dim // 2, kernel_size=4, stride=2, padding=1, bias=False),
                nn.InstanceNorm2d(curr_dim // 2, affine=True, track_running_stats=True),
                nn.ReLU(inplace=True)
            ]
            curr_dim //= 2
        self.upsampling = nn.Sequential(*up_blocks)

        # Output Block
        # Final convolution maps the features back to the standard RGB channels (3 channels)
        # Tanh activation squashes the output into the [-1, 1] range.
        self.output_block = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(curr_dim, img_channels, kernel_size=7, stride=1, padding=0, bias=False),
            nn.Tanh()
        )

    def forward(self, x, c):
        """
        Forward pass for the C3GAN generator.
        
        Args:
            x (Tensor): Input image tensor of shape (N, img_channels, H, W)
            c (Tensor): Target class label tensor of shape (N, num_classes)
            
        Returns:
            Tensor: Generated image of shape (N, img_channels, H, W)
        """
        # Spatially replicate the class label and concatenate it with the input image
        # c shape: (N, num_classes) -> (N, num_classes, 1, 1) -> (N, num_classes, H, W)
        c = c.view(c.size(0), c.size(1), 1, 1)
        c = c.repeat(1, 1, x.size(2), x.size(3))
        
        x = torch.cat([x, c], dim=1)
        
        # Pass through the generator layers
        x = self.initial_block(x)
        x = self.downsampling(x)
        x = self.residual_blocks(x)
        x = self.upsampling(x)
        out = self.output_block(x)
        
        return out
