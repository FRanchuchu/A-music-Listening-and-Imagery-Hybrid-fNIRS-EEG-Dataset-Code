import torch
import torch.nn as nn
import torch.nn.functional as F


class EEGNet(nn.Module):
    """
    Multimodal EEG-fNIRS Net: Adapted EEGNet for multimodal fusion
    """

    def __init__(self, n_classes=6, n_channels_eeg=30, n_channels_fnirs=40, 
                 n_timepoints_eeg=2200, n_timepoints_fnirs=110, 
                 F1=8, F2=16, D=2, kernel_length=64, dropout_rate=0.5):
        """
        Args:
            n_classes: Number of output classes
            n_channels_eeg: Number of EEG channels
            n_channels_fnirs: Number of fNIRS channels
            n_timepoints_eeg: Number of EEG time points
            n_timepoints_fnirs: Number of fNIRS time points
            F1: Number of temporal filters
            F2: Number of pointwise filters
            D: Depth multiplier for spatial filters
            kernel_length: Length of temporal convolution kernel
            dropout_rate: Dropout probability
        """
        super(EEGNet, self).__init__()

        # EEG branch
        self.eeg_conv1 = nn.Conv2d(1, F1, (1, kernel_length), padding=(0, kernel_length//2), bias=False)
        self.eeg_batchnorm1 = nn.BatchNorm2d(F1)
        self.eeg_conv2 = nn.Conv2d(F1, F1*D, (n_channels_eeg, 1), groups=F1, bias=False)
        self.eeg_batchnorm2 = nn.BatchNorm2d(F1*D)
        self.eeg_pooling1 = nn.AvgPool2d((1, 5))
        self.eeg_conv3 = nn.Conv2d(F1*D, F2, (1, 16), padding=(0, 8), bias=False)
        self.eeg_batchnorm3 = nn.BatchNorm2d(F2)
        self.eeg_pooling2 = nn.AvgPool2d((1, 8))

        # fNIRS branch (adapted for different dimensions)
        self.fnirs_conv1 = nn.Conv2d(1, F1, (1, kernel_length//20), padding=(0, (kernel_length//20)//2), bias=False)  # Smaller kernel
        self.fnirs_batchnorm1 = nn.BatchNorm2d(F1)
        self.fnirs_conv2 = nn.Conv2d(F1, F1*D, (n_channels_fnirs, 1), groups=F1, bias=False)
        self.fnirs_batchnorm2 = nn.BatchNorm2d(F1*D)
        self.fnirs_pooling1 = nn.AvgPool2d((1, 2))  # Smaller pooling for shorter sequences
        self.fnirs_conv3 = nn.Conv2d(F1*D, F2, (1, 4), padding=(0, 2), bias=False)  # Smaller kernel
        self.fnirs_batchnorm3 = nn.BatchNorm2d(F2)
        self.fnirs_pooling2 = nn.AvgPool2d((1, 2))

        # Dropout
        self.dropout = nn.Dropout(dropout_rate)

        # Calculate flattened sizes
        eeg_flattened_size = F2 * (n_timepoints_eeg // 40)
        fnirs_flattened_size = F2 * (n_timepoints_fnirs // 8)  # Adjusted pooling
        fused_size = eeg_flattened_size + fnirs_flattened_size

        self.classifier = nn.Linear(fused_size, n_classes)

    def forward(self, x_eeg, x_fnirs):
        """
        Args:
            x_eeg: EEG input tensor of shape (batch_size, n_channels_eeg, n_timepoints_eeg)
            x_fnirs: fNIRS input tensor of shape (batch_size, n_channels_fnirs, n_timepoints_fnirs)
        Returns:
            Output logits of shape (batch_size, n_classes)
        """
        # EEG branch
        x_eeg = x_eeg.unsqueeze(1)  # (batch, 1, C, T)
        x_eeg = self.eeg_conv1(x_eeg)
        x_eeg = self.eeg_batchnorm1(x_eeg)
        x_eeg = F.elu(x_eeg)
        x_eeg = self.eeg_conv2(x_eeg)
        x_eeg = self.eeg_batchnorm2(x_eeg)
        x_eeg = F.elu(x_eeg)
        x_eeg = self.eeg_pooling1(x_eeg)
        x_eeg = self.dropout(x_eeg)
        x_eeg = self.eeg_conv3(x_eeg)
        x_eeg = self.eeg_batchnorm3(x_eeg)
        x_eeg = F.elu(x_eeg)
        x_eeg = self.eeg_pooling2(x_eeg)
        x_eeg = self.dropout(x_eeg)
        x_eeg = x_eeg.view(x_eeg.size(0), -1)

        # fNIRS branch
        x_fnirs = x_fnirs.unsqueeze(1)  # (batch, 1, C, T)
        x_fnirs = self.fnirs_conv1(x_fnirs)
        x_fnirs = self.fnirs_batchnorm1(x_fnirs)
        x_fnirs = F.elu(x_fnirs)
        x_fnirs = self.fnirs_conv2(x_fnirs)
        x_fnirs = self.fnirs_batchnorm2(x_fnirs)
        x_fnirs = F.elu(x_fnirs)
        x_fnirs = self.fnirs_pooling1(x_fnirs)
        x_fnirs = self.dropout(x_fnirs)
        x_fnirs = self.fnirs_conv3(x_fnirs)
        x_fnirs = self.fnirs_batchnorm3(x_fnirs)
        x_fnirs = F.elu(x_fnirs)
        x_fnirs = self.fnirs_pooling2(x_fnirs)
        x_fnirs = self.dropout(x_fnirs)
        x_fnirs = x_fnirs.view(x_fnirs.size(0), -1)

        # Fusion: concatenate
        x = torch.cat([x_eeg, x_fnirs], dim=1)
        x = self.classifier(x)
        return x


def create_eegnet(n_classes=6, n_channels_eeg=30, n_channels_fnirs=40, 
                 n_timepoints_eeg=2200, n_timepoints_fnirs=110, **kwargs):
    """
    Factory function to create multimodal EEGNet model
    """
    return EEGNet(n_classes=n_classes, n_channels_eeg=n_channels_eeg, n_channels_fnirs=n_channels_fnirs,
                 n_timepoints_eeg=n_timepoints_eeg, n_timepoints_fnirs=n_timepoints_fnirs, **kwargs)


if __name__ == "__main__":
    # Test the model
    model = EEGNet(n_classes=6, n_channels_eeg=30, n_channels_fnirs=40, 
                  n_timepoints_eeg=2200, n_timepoints_fnirs=110)
    x_eeg = torch.randn(16, 30, 2200)  # batch_size=16, eeg_channels=30, timepoints=2200
    x_fnirs = torch.randn(16, 40, 110)  # batch_size=16, fnirs_channels=40, timepoints=110
    output = model(x_eeg, x_fnirs)
    print(f"EEG Input shape: {x_eeg.shape}")
    print(f"fNIRS Input shape: {x_fnirs.shape}")
    print(f"Output shape: {output.shape}")
    params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {params}")