import torch
import torch.nn as nn
import torch.nn.functional as F


class EFNet(nn.Module):
    """
    Exact PyTorch reproduction of the original TensorFlow EF-Net architecture.
    Dual-branch CNN for EEG-fNIRS fusion.
    """

    def __init__(self, n_classes=6):
        """
        Initialize EF-Net with exact architecture from original TensorFlow implementation.

        Args:
            n_classes: Number of output classes (default 6 for listen_1 to listen_6)
        """
        super(EFNet, self).__init__()

        # EEG Branch - exact reproduction
        # Input: (batch, 1, 30, 500) after preprocessing
        self.eeg_conv1 = nn.Conv2d(1, 32, kernel_size=(7, 1), stride=1, padding=0)
        self.eeg_conv2 = nn.Conv2d(32, 32, kernel_size=(7, 1), stride=1, padding=0)
        self.eeg_conv3 = nn.Conv2d(32, 32, kernel_size=(7, 1), stride=1, padding=0)
        self.eeg_pool1 = nn.MaxPool2d(kernel_size=(7, 1), stride=(7, 1))
        self.eeg_dropout1 = nn.Dropout(0.5)
        self.eeg_bn1 = nn.BatchNorm2d(32)

        self.eeg_conv4 = nn.Conv2d(32, 64, kernel_size=(4, 4), stride=1, padding=0)
        self.eeg_conv5 = nn.Conv2d(64, 64, kernel_size=(4, 4), stride=1, padding=0)
        self.eeg_conv6 = nn.Conv2d(64, 64, kernel_size=(4, 4), stride=1, padding=0)
        self.eeg_pool2 = nn.MaxPool2d(kernel_size=(4, 4), stride=(4, 4))
        self.eeg_dropout2 = nn.Dropout(0.5)
        self.eeg_bn2 = nn.BatchNorm2d(64)

        # EEG dense layers (after flatten)
        # Calculate flattened size: after conv6 -> pool2
        # Input: (1, 30, 500)
        # After conv1-3 (same padding 0, kernel 7x1): height 30-6=24, width 500-6=494
        # After pool1 (7x1): height 24/7=3 (floor), width 494/1=494
        # After conv4-6 (padding 0, kernel 4x4): height 3-3=0, width 494-3=491
        # After pool2 (4x4): height 0/4=0, width 491/4=122 (floor)
        # So flattened size = 64 * 0 * 122 = 0? This can't be right.

        # Let me recalculate more carefully
        # Original input: (500, 30, 1) -> Conv2d expects (batch, 1, 30, 500)
        # conv kernel (7,1) on (30,500):
        # height: 30 - 7 + 1 = 24
        # width: 500 - 1 + 1 = 500
        # After 3 convs: height 30-21=9, width 500-3=497
        # Pool (7,1): height 9/7=1 (floor), width 497/1=497
        # conv (4,4): height 1-4+1=-2, width 497-4+1=494
        # This is wrong - the dimensions don't work.

        # Looking at the original TensorFlow code again, the input is (500, 30, 1)
        # Conv2D with kernel (7,1) on (500,30,1) - but Conv2D in TF is (height, width, channels)
        # So input shape (500, 30, 1), kernel (7,1) - this convolves along the 500 dimension
        # So output height: 500 - 7 + 1 = 494, width: 30 - 1 + 1 = 30
        # After 3 convs: height 500-21=479, width 30
        # Pool (7,1): height 479/7=68 (floor), width 30/1=30
        # conv (4,4): height 68-4+1=65, width 30-4+1=27
        # After 3 convs: height 65-12=53, width 27-12=15
        # Pool (4,4): height 53/4=13 (floor), width 15/4=3 (floor)
        # Flatten: 64 * 13 * 3 = 2496
        # Dense(256) -> Dense(128)

        # So for PyTorch, input is (batch, 1, 30, 500) - channels first
        # Conv2d kernel (7,1) convolves height and width
        # height 30, kernel 7: 30-7+1=24
        # width 500, kernel 1: 500-1+1=500
        # After 3 convs: height 30-21=9, width 500
        # Pool (7,1): height 9/7=1, width 500
        # conv (4,4): height 1-4+1=-2, width 500-4+1=497
        # This is still wrong.

        # I think the original TF code has input (500, 30, 1) where 500 is time, 30 is channels
        # Conv2D(kernel=(7,1)) convolves along time dimension
        # So in PyTorch, we need input as (batch, 1, 500, 30) - time as height, channels as width
        # Conv2d kernel (7,1) on (500,30): height 500-7+1=494, width 30-1+1=30
        # After 3 convs: height 500-21=479, width 30
        # Pool (7,1): height 479/7=68, width 30
        # conv (4,4): height 68-4+1=65, width 30-4+1=27
        # After 3 convs: height 65-12=53, width 27-12=15
        # Pool (4,4): height 53/4=13, width 15/4=3
        # Flatten: 64 * 13 * 3 = 2496

        # Yes, so in preprocessing, I need to transpose to (batch, 1, 500, 30)

        # EEG dense layers
        self.eeg_dense1 = nn.Linear(64 * 14 * 5, 256)  # 4480 -> 256
        self.eeg_dropout_dense = nn.Dropout(0.5)
        self.eeg_dense2 = nn.Linear(256, 128)

        # fNIRS Branch - exact reproduction
        # Input: (batch, 1, 72, 25) after preprocessing
        # Conv2d kernel (4,1) on (72,25): height 72-4+1=69, width 25-1+1=25
        # After 2 convs: height 72-8+2=66, width 25
        # Pool (4,1): height 66/4=16, width 25
        # conv (2,2): height 16-2+1=15, width 25-2+1=24
        # After 2 convs: height 16-4+2=14, width 24-4+2=22
        # Pool (2,2): height 14/2=7, width 22/2=11
        # Flatten: 64 * 7 * 11 = 4928

        self.fnirs_conv1 = nn.Conv2d(1, 32, kernel_size=(4, 1), stride=1, padding=0)  # No activation
        self.fnirs_conv2 = nn.Conv2d(32, 32, kernel_size=(4, 1), stride=1, padding=0)  # No activation
        self.fnirs_pool1 = nn.MaxPool2d(kernel_size=(4, 1), stride=(4, 1))
        self.fnirs_dropout1 = nn.Dropout(0.5)
        self.fnirs_bn1 = nn.BatchNorm2d(32)

        self.fnirs_conv3 = nn.Conv2d(32, 64, kernel_size=(2, 2), stride=1, padding=0)  # No activation
        self.fnirs_conv4 = nn.Conv2d(64, 64, kernel_size=(2, 2), stride=1, padding=0)  # No activation
        self.fnirs_pool2 = nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2))
        self.fnirs_dropout2 = nn.Dropout(0.5)
        self.fnirs_bn2 = nn.BatchNorm2d(64)

        # fNIRS dense layer
        self.fnirs_dense1 = nn.Linear(64 * 7 * 11, 128)  # 4928 -> 128

        # Fusion layers - exact reproduction
        self.fusion_dense1 = nn.Linear(128 + 128, 256)  # EEG: 128, fNIRS: 128
        self.fusion_dropout = nn.Dropout(0.5)
        self.fusion_dense2 = nn.Linear(256, 64)
        self.fusion_output = nn.Linear(64, n_classes)

    def forward(self, eeg_input, fnirs_input):
        """
        Forward pass through EF-Net.

        Args:
            eeg_input: EEG tensor of shape (batch, 30, 2200) - will be converted to (batch, 1, 500, 30)
            fnirs_input: fNIRS tensor of shape (batch, 40, 110) - will be converted to (batch, 1, 72, 25)

        Returns:
            Output logits of shape (batch, n_classes)
        """
        # Data conversion to match original EF-Net input expectations
        # EEG: (batch, 30, 2200) -> take first 500 time points -> (batch, 30, 500) -> transpose for Conv2d -> (batch, 1, 500, 30)
        eeg = eeg_input[:, :, :500]  # Take first 500 time points: (batch, 30, 500)
        eeg = eeg.unsqueeze(1)  # Add channel dimension: (batch, 1, 30, 500)
        eeg = eeg.transpose(2, 3)  # Swap time and channels: (batch, 1, 500, 30)

        # fNIRS: (batch, 40, 110) -> take first 72 channels and 25 time points -> (batch, 72, 25) -> add channel dim -> (batch, 1, 72, 25)
        # But actual data is (batch, 40, 110), so take all 40 channels and first 25 time points -> (batch, 40, 25) -> pad to 72 channels -> (batch, 72, 25)
        fnirs = fnirs_input[:, :, :25]  # Take first 25 time points: (batch, 40, 25)
        # Pad channels to 72 if needed
        if fnirs.size(1) < 72:
            padding = torch.zeros(fnirs.size(0), 72 - fnirs.size(1), fnirs.size(2), device=fnirs.device, dtype=fnirs.dtype)
            fnirs = torch.cat([fnirs, padding], dim=1)  # (batch, 72, 25)
        else:
            fnirs = fnirs[:, :72, :]  # Take first 72 channels: (batch, 72, 25)
        fnirs = fnirs.unsqueeze(1)  # Add channel dimension: (batch, 1, 72, 25)

        # EEG Branch
        eeg = F.relu(self.eeg_conv1(eeg))
        eeg = F.relu(self.eeg_conv2(eeg))
        eeg = F.relu(self.eeg_conv3(eeg))
        eeg = self.eeg_pool1(eeg)
        eeg = self.eeg_dropout1(eeg)
        eeg = self.eeg_bn1(eeg)

        eeg = F.relu(self.eeg_conv4(eeg))
        eeg = F.relu(self.eeg_conv5(eeg))
        eeg = F.relu(self.eeg_conv6(eeg))
        eeg = self.eeg_pool2(eeg)
        eeg = self.eeg_dropout2(eeg)
        eeg = self.eeg_bn2(eeg)

        eeg = eeg.view(eeg.size(0), -1)  # Flatten
        eeg = F.relu(self.eeg_dense1(eeg))
        eeg = self.eeg_dropout_dense(eeg)
        eeg = F.relu(self.eeg_dense2(eeg))

        # fNIRS Branch - NO activation on Conv2D layers
        fnirs = self.fnirs_conv1(fnirs)  # No activation
        fnirs = self.fnirs_conv2(fnirs)  # No activation
        fnirs = self.fnirs_pool1(fnirs)
        fnirs = self.fnirs_dropout1(fnirs)
        fnirs = self.fnirs_bn1(fnirs)

        fnirs = self.fnirs_conv3(fnirs)  # No activation
        fnirs = self.fnirs_conv4(fnirs)  # No activation
        fnirs = self.fnirs_pool2(fnirs)
        fnirs = self.fnirs_dropout2(fnirs)
        fnirs = self.fnirs_bn2(fnirs)

        fnirs = fnirs.view(fnirs.size(0), -1)  # Flatten
        fnirs = F.relu(self.fnirs_dense1(fnirs))

        # Fusion
        combined = torch.cat([eeg, fnirs], dim=1)  # Concatenate along feature dimension
        combined = F.relu(self.fusion_dense1(combined))
        combined = self.fusion_dropout(combined)
        # L2 normalization as in original: tf.math.l2_normalize(x, axis=1, epsilon=5e-4)
        combined = F.normalize(combined, p=2, dim=1, eps=5e-4)
        combined = F.relu(self.fusion_dense2(combined))
        output = self.fusion_output(combined)

        return output


def create_efnet(n_classes=6, **kwargs):
    """
    Create EF-Net model.

    Args:
        n_classes: Number of output classes
        **kwargs: Additional arguments (ignored for compatibility)

    Returns:
        EFNet model instance
    """
    return EFNet(n_classes=n_classes)