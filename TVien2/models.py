import torch
import torch.nn as nn
import torch.nn.functional as F

# =====================================================================
# BÀI 7: MÔ HÌNH BASELINE (1D-CNN + LSTM)
# Phụ trách bởi Thành viên 1
# =====================================================================
class BaselineECGModel(nn.Module):
    """
    Mô hình Baseline đơn giản cho Bài 7.
    Đầu vào: (Batch, Channels=12, Length=1000)
    Đầu ra: (Batch, Num_Classes=5)
    """
    def __init__(self, in_channels=12, num_classes=5):
        super(BaselineECGModel, self).__init__()
        
        # 1D-CNN Backbone để trích xuất đặc trưng cục bộ
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2), # (Batch, 32, 500)
            
            nn.Conv1d(32, 64, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2), # (Batch, 64, 250)
            
            nn.Conv1d(64, 128, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(2)  # (Batch, 128, 125)
        )
        
        # LSTM để học quan hệ thời gian
        # Đầu vào LSTM: (Batch, Seq_len=125, Input_size=128)
        self.lstm = nn.LSTM(input_size=128, hidden_size=64, num_layers=1, 
                            batch_first=True, bidirectional=False)
        
        # Lớp phân loại Dense
        self.fc = nn.Linear(64, num_classes)
        
    def forward(self, x):
        # Trích xuất đặc trưng tích chập 1D
        x_features = self.conv(x) # shape: (batch, 128, 125)
        
        # Đổi trục để đưa vào LSTM: (batch, seq_len, features)
        x_lstm_in = x_features.transpose(1, 2) # shape: (batch, 125, 128)
        
        # Cho qua LSTM
        lstm_out, (h_n, c_n) = self.lstm(x_lstm_in)
        
        # Lấy trạng thái ẩn cuối cùng của LSTM (h_n của lớp cuối cùng)
        last_hidden = lstm_out[:, -1, :] # shape: (batch, 64)
        
        # Phân loại
        logits = self.fc(last_hidden) # shape: (batch, 5)
        return logits


# =====================================================================
# BÀI 7: MÔ HÌNH CẢI TIẾN TỐI ƯU (MULTI-SCALE 1D-CNN + BiLSTM)
# Phụ trách bởi Thành viên 2
# =====================================================================
class MultiScaleConvBlock(nn.Module):
    """
    Khối Tích chập Đa tỉ lệ (Multi-Scale Convolutional Block).
    Cho tín hiệu qua 3 kích thước kernel song song (3, 5, 7) và ghép lại.
    """
    def __init__(self, in_channels, out_channels):
        super(MultiScaleConvBlock, self).__init__()
        # Đảm bảo out_channels chia hết cho 3
        assert out_channels % 3 == 0, "out_channels phải chia hết cho 3"
        branch_channels = out_channels // 3
        
        self.branch1 = nn.Sequential(
            nn.Conv1d(in_channels, branch_channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(branch_channels),
            nn.ReLU()
        )
        self.branch2 = nn.Sequential(
            nn.Conv1d(in_channels, branch_channels, kernel_size=5, padding=2),
            nn.BatchNorm1d(branch_channels),
            nn.ReLU()
        )
        self.branch3 = nn.Sequential(
            nn.Conv1d(in_channels, branch_channels, kernel_size=7, padding=3),
            nn.BatchNorm1d(branch_channels),
            nn.ReLU()
        )
        
    def forward(self, x):
        out1 = self.branch1(x)
        out2 = self.branch2(x)
        out3 = self.branch3(x)
        # Ghép nối các đặc trưng theo chiều kênh (Channel dimension)
        return torch.cat([out1, out2, out3], dim=1)


class MultiScaleECGModel(nn.Module):
    """
    Mô hình cải tiến tối ưu cho Bài 7.
    Sử dụng Multi-scale Conv1D song song kết hợp Bidirectional LSTM 2 lớp.
    """
    def __init__(self, in_channels=12, num_classes=5):
        super(MultiScaleECGModel, self).__init__()
        
        self.block1 = nn.Sequential(
            MultiScaleConvBlock(in_channels, 96), # Kernel 3, 5, 7
            nn.MaxPool1d(2) # (Batch, 96, 500)
        )
        self.block2 = nn.Sequential(
            MultiScaleConvBlock(96, 192),
            nn.MaxPool1d(2) # (Batch, 192, 250)
        )
        self.block3 = nn.Sequential(
            MultiScaleConvBlock(192, 384),
            nn.MaxPool1d(2) # (Batch, 384, 125)
        )
        
        # BiLSTM 2 lớp với Dropout
        self.bilstm = nn.LSTM(input_size=384, hidden_size=64, num_layers=2,
                             batch_first=True, bidirectional=True, dropout=0.3)
        
        # Lớp phân loại: đầu ra BiLSTM có kích thước hidden_size * 2 = 128
        self.fc = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )
        
    def extract_features(self, x):
        # Trích xuất đặc trưng từ khối Multi-scale CNN
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x) # shape: (batch, 384, 125)
        
        x = x.transpose(1, 2) # shape: (batch, 125, 384)
        
        # Đi qua BiLSTM
        lstm_out, _ = self.bilstm(x) # shape: (batch, 125, 128)
        
        # Global Average Pooling qua chiều thời gian (seq_len)
        fused_features = torch.mean(lstm_out, dim=1) # shape: (batch, 128)
        return fused_features

    def forward(self, x):
        features = self.extract_features(x)
        logits = self.fc(features)
        return logits


# =====================================================================
# BÀI 23: MÔ HÌNH HỢP NHẤT ĐA NGUỒN CÓ ATTENTION (MULTIMODAL)
# Phụ trách bởi Thành viên 2 (kế thừa từ Thành viên 1)
# =====================================================================
class ImageBranch2DCNN(nn.Module):
    """
    Nhánh xử lý Ảnh đồ thị ECG (2D-CNN).
    Đầu vào: (Batch, Channels=1, Height=128, Width=128)
    Đầu ra: (Batch, Features=128)
    """
    def __init__(self):
        super(ImageBranch2DCNN, self).__init__()
        
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2), # (Batch, 16, 64, 64)
            
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2), # (Batch, 32, 32, 32)
            
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2), # (Batch, 64, 16, 16)
            
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2), # (Batch, 128, 8, 8)
            
            nn.AdaptiveAvgPool2d((1, 1)) # (Batch, 128, 1, 1)
        )
        
    def forward(self, x):
        x = self.features(x)
        return torch.flatten(x, 1) # shape: (Batch, 128)


class TabularBranchMLP(nn.Module):
    """
    Nhánh xử lý đặc trưng Số nhân khẩu học (Tuổi, Giới tính, Chiều cao, Cân nặng).
    Đầu vào: (Batch, Features=4)
    Đầu ra: (Batch, Features=64)
    """
    def __init__(self):
        super(TabularBranchMLP, self).__init__()
        
        self.mlp = nn.Sequential(
            nn.Linear(4, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2),
            
            nn.Linear(32, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
    def forward(self, x):
        return self.mlp(x) # shape: (Batch, 64)


class ModalityAttentionFusion(nn.Module):
    """
    Lớp hợp nhất đặc trưng dựa trên cơ chế Modality-level Attention.
    Tính toán trọng số động cho từng luồng dữ liệu (Ảnh, Tín hiệu, Số).
    Đầu vào: Đặc trưng Ảnh (batch, 128), Đặc trưng Tín hiệu (batch, 128), Đặc trưng Số (batch, 64)
    Đầu ra: Đặc trưng Hợp nhất (batch, 64) và Trọng số Attention (batch, 3)
    """
    def __init__(self, seq_dim=128, img_dim=128, tab_dim=64, projection_dim=64):
        super(ModalityAttentionFusion, self).__init__()
        
        # Đưa các đặc trưng về cùng một số chiều (Projection Space)
        self.proj_seq = nn.Linear(seq_dim, projection_dim)
        self.proj_img = nn.Linear(img_dim, projection_dim)
        self.proj_tab = nn.Linear(tab_dim, projection_dim)
        
        # Mạng tính điểm Attention cho từng modality
        self.attention_score = nn.Sequential(
            nn.Linear(projection_dim, 16),
            nn.Tanh(),
            nn.Linear(16, 1)
        )
        
    def forward(self, seq_feat, img_feat, tab_feat):
        # 1. Project về cùng chiều
        proj_seq = self.proj_seq(seq_feat) # (batch, 64)
        proj_img = self.proj_img(img_feat) # (batch, 64)
        proj_tab = self.proj_tab(tab_feat) # (batch, 64)
        
        # 2. Tính điểm số (score) cho từng nhánh
        score_seq = self.attention_score(proj_seq) # (batch, 1)
        score_img = self.attention_score(proj_img) # (batch, 1)
        score_tab = self.attention_score(proj_tab) # (batch, 1)
        
        # Ghép các điểm số lại thành vector kích thước (batch, 3)
        scores = torch.cat([score_seq, score_img, score_tab], dim=1) # (batch, 3)
        
        # 3. Tính trọng số Attention thông qua Softmax
        attn_weights = F.softmax(scores, dim=1) # (batch, 3) -> tổng bằng 1.0 cho mỗi hàng
        
        # 4. Tính toán đặc trưng hợp nhất dạng tổng có trọng số
        # Tách trọng số của từng nhánh
        alpha_seq = attn_weights[:, 0:1] # (batch, 1)
        alpha_img = attn_weights[:, 1:2] # (batch, 1)
        alpha_tab = attn_weights[:, 2:3] # (batch, 1)
        
        fused_features = (alpha_seq * proj_seq) + (alpha_img * proj_img) + (alpha_tab * proj_tab) # (batch, 64)
        
        return fused_features, attn_weights


class MultimodalAttentionNetwork(nn.Module):
    """
    Hệ thống phân loại hợp nhất đa nguồn (Bài 23).
    Đầu vào:
      - x_seq: Tín hiệu ECG thô, shape (Batch, 12, 1000)
      - x_img: Ảnh đồ thị ECG, shape (Batch, 1, 128, 128)
      - x_tab: Thông số bệnh nhân, shape (Batch, 4)
    Đầu ra:
      - logits: Chẩn đoán 5 bệnh, shape (Batch, 5)
      - weights: Trọng số phân bổ của 3 nguồn dữ liệu, shape (Batch, 3)
    """
    def __init__(self, num_classes=5):
        super(MultimodalAttentionNetwork, self).__init__()
        
        # 3 Nhánh xử lý độc lập
        self.seq_branch = MultiScaleECGModel(in_channels=12, num_classes=num_classes)
        self.img_branch = ImageBranch2DCNN()
        self.tab_branch = TabularBranchMLP()
        
        # Khối Attention Fusion
        self.fusion = ModalityAttentionFusion(seq_dim=128, img_dim=128, tab_dim=64, projection_dim=64)
        
        # Bộ phân loại cuối cùng
        self.classifier = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, num_classes)
        )
        
    def forward(self, x_seq, x_img, x_tab):
        # 1. Trích xuất đặc trưng từ từng nhánh
        # Đối với x_seq, ta chỉ lấy phần đặc trưng ẩn (không lấy logits đầu ra)
        seq_feat = self.seq_branch.extract_features(x_seq) # (Batch, 128)
        img_feat = self.img_branch(x_img)                  # (Batch, 128)
        tab_feat = self.tab_branch(x_tab)                  # (Batch, 64)
        
        # 2. Hợp nhất bằng Attention
        fused_feat, attn_weights = self.fusion(seq_feat, img_feat, tab_feat) # (Batch, 64), (Batch, 3)
        
        # 3. Phân loại
        logits = self.classifier(fused_feat) # (Batch, 5)
        
        return logits, attn_weights


if __name__ == '__main__':
    # Kiểm tra kích thước đầu vào và đầu ra của các mô hình
    x_seq = torch.randn(2, 12, 1000)
    x_img = torch.randn(2, 1, 128, 128)
    x_tab = torch.randn(2, 4)
    
    # 1. Test Baseline Model
    baseline = BaselineECGModel()
    y_base = baseline(x_seq)
    print("Baseline output shape:", y_base.shape) # Expected: (2, 5)
    
    # 2. Test Multi-scale Model
    mscale = MultiScaleECGModel()
    y_mscale = mscale(x_seq)
    print("Multi-scale output shape:", y_mscale.shape) # Expected: (2, 5)
    
    # 3. Test Multimodal Model
    multimodal = MultimodalAttentionNetwork()
    y_multi, w = multimodal(x_seq, x_img, x_tab)
    print("Multimodal output shape:", y_multi.shape) # Expected: (2, 5)
    print("Attention weights shape:", w.shape) # Expected: (2, 3)
    print("Attention weights example (Sum = 1):", w[0].tolist(), "-> Sum:", w[0].sum().item())
