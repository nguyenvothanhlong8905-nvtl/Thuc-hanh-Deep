import os
import json
import numpy as np
import torch
import torch.nn.functional as F
from flask import Flask, jsonify, render_template, request

# Import mô hình
from models import BaselineECGModel, MultiScaleECGModel, MultimodalAttentionNetwork

app = Flask(__name__)

# Thiết lập đường dẫn dữ liệu
DATA_DIR = 'processed'
DATA_FILE = os.path.join(DATA_DIR, 'ptbxl_processed.npz')

# Biến toàn cục chứa dữ liệu và mô hình
dataset = None
model_bai7 = None
model_bai23 = None
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def load_resources():
    global dataset, model_bai7, model_bai23
    
    # 1. Tải dữ liệu kiểm thử (Test)
    if os.path.exists(DATA_FILE):
        try:
            dataset = np.load(DATA_FILE)
            print("Successfully loaded test dataset.")
        except Exception as e:
            print(f"Error loading dataset: {e}")
            
    # 2. Tải mô hình Bài 7 (Cải tiến Multi-scale)
    model_bai7_path = os.path.join(DATA_DIR, 'improved_ecg.pt')
    if os.path.exists(model_bai7_path):
        try:
            model_bai7 = MultiScaleECGModel()
            model_bai7.load_state_dict(torch.load(model_bai7_path, map_location=device))
            model_bai7.to(device)
            model_bai7.eval()
            print("Successfully loaded Bài 7 Model.")
        except Exception as e:
            print(f"Error loading Bài 7 Model: {e}")
            
    # 3. Tải mô hình Bài 23 (Multimodal Attention)
    model_bai23_path = os.path.join(DATA_DIR, 'multimodal_ecg.pt')
    if os.path.exists(model_bai23_path):
        try:
            model_bai23 = MultimodalAttentionNetwork()
            model_bai23.load_state_dict(torch.load(model_bai23_path, map_location=device))
            model_bai23.to(device)
            model_bai23.eval()
            print("Successfully loaded Bài 23 Model.")
        except Exception as e:
            print(f"Error loading Bài 23 Model: {e}")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/status')
def status():
    """
    Trả về trạng thái hoạt động của Server (Đã train xong mô hình hay đang chạy thử nghiệm).
    """
    load_resources() # Cập nhật tài nguyên
    has_data = dataset is not None
    has_models = (model_bai7 is not None) and (model_bai23 is not None)
    
    return jsonify({
        'status': 'ready' if (has_data and has_models) else 'mock_mode',
        'has_data': has_data,
        'has_models': has_models,
        'device': str(device)
    })

@app.route('/api/samples')
def get_samples():
    """
    Trả về danh sách 15 ca bệnh mẫu trong tập Test để người dùng chọn.
    """
    load_resources()
    classes = ['NORM', 'MI', 'STTC', 'CD', 'HYP']
    
    if dataset is None:
        # Nếu chưa có dữ liệu thật, trả về danh sách mock demo
        mock_samples = []
        for i in range(15):
            mock_samples.append({
                'index': i,
                'ecg_id': 20000 + i,
                'age': int(45 + i * 2.5),
                'sex': 'Male' if i % 2 == 0 else 'Female',
                'actual': [classes[i % 5]]
            })
        return jsonify(mock_samples)
    
    # Có dữ liệu thật: Trích xuất thông tin
    test_ecg_ids = dataset['test_ecg_ids']
    x_num = dataset['x_test_num']
    y_test = dataset['y_test']
    
    # Lấy thông số thực tế chưa chuẩn hóa từ df gốc để hiển thị đúng tuổi tác
    # Ta dùng scaler nghịch đảo hoặc đọc từ file npz trực tiếp.
    # Trong file npz, x_test_num đã được chuẩn hóa Z-score.
    # Ta có thể khôi phục giá trị thực tế tương đối:
    # Cấu trúc: [age, sex, height, weight]
    # Giới tính: 0 = Nữ, 1 = Nam
    samples = []
    num_samples = min(20, len(test_ecg_ids))
    for idx in range(num_samples):
        # Trọng số chuẩn hóa ước lượng ngược (hoặc chỉ dùng giá trị chuẩn hóa để tính toán)
        # Để đơn giản, ta đọc trực tiếp từ vector số:
        sex_val = x_num[idx][1]
        sex_str = "Male" if sex_val > 0 else "Female"
        
        # Nhãn thực tế
        labels_indices = np.where(y_test[idx] == 1.0)[0]
        actual_labels = [classes[li] for li in labels_indices]
        
        samples.append({
            'index': idx,
            'ecg_id': int(test_ecg_ids[idx]),
            'sex': sex_str,
            'actual': actual_labels
        })
        
    return jsonify(samples)

@app.route('/api/ecg/<int:idx>')
def get_ecg_details(idx):
    """
    Trả về chi tiết tín hiệu sóng ECG và thông số nhân khẩu học của mẫu bệnh nhân.
    """
    load_resources()
    
    if dataset is None:
        # Trả về tín hiệu demo dạng sin nếu chưa có dữ liệu thật
        t = np.linspace(0, 10, 1000)
        signal = np.zeros((1000, 12))
        for lead in range(12):
            signal[:, lead] = np.sin(t * (lead + 1)) * np.exp(-t/5)
            # Thêm xung nhịp tim giả lập
            for beat in range(1, 10):
                signal[beat*100:beat*100+10, lead] += 1.5 * (lead % 2 * 2 - 1)
                
        return jsonify({
            'ecg_id': 20000 + idx,
            'age': 55,
            'sex': 'Male' if idx % 2 == 0 else 'Female',
            'height': 170.0,
            'weight': 65.0,
            'signal': signal.tolist(), # Gửi mảng tín hiệu 12 kênh
            'image_available': False
        })
        
    # Lấy dữ liệu thật từ tập test
    x_seq = dataset['x_test_seq'][idx] # (1000, 12)
    x_num = dataset['x_test_num'][idx] # (4,) - [age, sex, height, weight]
    
    # Khôi phục thông số thô (ước lượng gần đúng từ StandardScaler trung bình)
    # Tuổi trung bình ~ 60, std ~ 18
    # Chiều cao trung bình ~ 166, std ~ 11
    # Cân nặng trung bình ~ 70, std ~ 15
    age = int(x_num[0] * 18 + 60)
    sex = "Male" if x_num[1] > 0 else "Female"
    height = float(x_num[2] * 11 + 166)
    weight = float(x_num[3] * 15 + 70)
    
    # Chuyển đổi mảng tín hiệu để vẽ đồ thị
    return jsonify({
        'ecg_id': int(dataset['test_ecg_ids'][idx]),
        'age': max(5, min(110, age)), # Clip cho hợp lý
        'sex': sex,
        'height': round(max(100, min(220, height)), 1),
        'weight': round(max(30, min(180, weight)), 1),
        'signal': x_seq.tolist(),
        'image_available': True
    })

@app.route('/api/predict/<int:idx>')
def run_predict(idx):
    """
    Chạy suy luận chẩn đoán bằng mô hình Bài 7 và Bài 23.
    """
    load_resources()
    classes = ['NORM', 'MI', 'STTC', 'CD', 'HYP']
    
    # Kịch bản 1: Chưa có mô hình thật (Mock Mode)
    if model_bai7 is None or model_bai23 is None or dataset is None:
        # Sinh kết quả giả lập ngẫu nhiên
        np.random.seed(idx)
        probs_bai7 = np.random.dirichlet(np.ones(5) * 2)[0]
        probs_bai23 = np.random.dirichlet(np.ones(5) * 3)[0]
        
        # Tạo trọng số attention giả lập (Seq, Img, Tab)
        attn_weights = np.random.dirichlet([5, 3, 2])[0]
        
        # Dự đoán nhãn
        pred_bai7 = {classes[i]: float(probs_bai7[i]) for i in range(5)}
        pred_bai23 = {classes[i]: float(probs_bai23[i]) for i in range(5)}
        
        return jsonify({
            'mode': 'demo_mock',
            'predict_bai7': pred_bai7,
            'predict_bai23': pred_bai23,
            'attention': {
                'sequence': float(attn_weights[0]),
                'image': float(attn_weights[1]),
                'tabular': float(attn_weights[2])
            }
        })
        
    # Kịch bản 2: Đã huấn luyện xong, chạy mô hình PyTorch thực tế
    # Lấy mẫu dữ liệu thứ idx
    x_seq_val = dataset['x_test_seq'][idx] # (1000, 12)
    x_img_val = dataset['x_test_img'][idx] # (1, 128, 128)
    x_num_val = dataset['x_test_num'][idx] # (4,)
    
    # Chuyển thành tensor PyTorch và tạo batch size = 1
    tensor_seq = torch.tensor(x_seq_val, dtype=torch.float32).permute(1, 0).unsqueeze(0).to(device) # (1, 12, 1000)
    tensor_img = torch.tensor(x_img_val, dtype=torch.float32).unsqueeze(0).to(device) # (1, 1, 128, 128)
    tensor_num = torch.tensor(x_num_val, dtype=torch.float32).unsqueeze(0).to(device) # (1, 4)
    
    # Chạy suy luận
    with torch.no_grad():
        # Bài 7 (Mô hình Cải tiến Multi-scale BiLSTM)
        logits_bai7 = model_bai7(tensor_seq)
        probs_bai7 = torch.sigmoid(logits_bai7).squeeze(0).cpu().numpy()
        
        # Bài 23 (Mô hình Hợp nhất đa nguồn có Attention)
        logits_bai23, attn_w = model_bai23(tensor_seq, tensor_img, tensor_num)
        probs_bai23 = torch.sigmoid(logits_bai23).squeeze(0).cpu().numpy()
        attn_w = attn_w.squeeze(0).cpu().numpy() # [seq, img, tab]
        
    pred_bai7 = {classes[i]: float(probs_bai7[i]) for i in range(5)}
    pred_bai23 = {classes[i]: float(probs_bai23[i]) for i in range(5)}
    
    return jsonify({
        'mode': 'pytorch_inference',
        'predict_bai7': pred_bai7,
        'predict_bai23': pred_bai23,
        'attention': {
            'sequence': float(attn_w[0]),
            'image': float(attn_w[1]),
            'tabular': float(attn_w[2])
        }
    })

if __name__ == '__main__':
    # Tạo thư mục templates nếu chưa có
    os.makedirs('templates', exist_ok=True)
    load_resources()
    print("Flask app starting on http://127.0.0.1:5000/")
    app.run(debug=True, port=5000)
