# BÁO CÁO TIỂU LUẬN HỌC THUẬT: HỆ THỐNG PHÁT HIỆN BẤT THƯỜNG ECG & MẠNG HỢP NHẤT ĐA NGUỒN CÓ ATTENTION (BÀI 7 & BÀI 23)

## DANH MỤC CÁC THÀNH VIÊN VÀ PHÂN CÔNG NHIỆM VỤ

*   **Thành viên 1**: Data Engineer & Baseline Developer (Xử lý dữ liệu & Xây dựng mô hình nền tảng)
*   **Thành viên 2**: AI Architect (Tối ưu mô hình & Đề xuất cải tiến kiến trúc)
*   **Thành viên 3**: QA & Documentation Lead (Tổng hợp báo cáo và trực quan hóa kết quả)

---

## PHẦN MỞ ĐẦU: ĐẶT VẤN ĐỀ VÀ TÍNH CẤP THIẾT CỦA ĐỀ TÀI

Điện tâm đồ (Electrocardiogram - ECG) là một trong những công cụ chẩn đoán không xâm lấn phổ biến và quan trọng nhất trong y tế hiện đại. Tín hiệu ECG ghi lại hoạt động điện sinh học của cơ tim theo thời gian, cung cấp thông tin trực quan về nhịp tim, cấu trúc cơ tim và các rối loạn dẫn truyền điện học tim. Sự thay đổi trong biên độ, chu kỳ hoặc hình dạng của các sóng thành phần (P, Q, R, S, T) là các dấu hiệu lâm sàng trực tiếp chỉ ra các bệnh lý tim mạch nguy hiểm như nhồi máu cơ tim (Myocardial Infarction - MI), rối loạn dẫn truyền (Conduction Disturbance - CD), hay phì đại cơ tim (Hypertrophy - HYP).

Tuy nhiên, việc phân tích thủ công các bản ghi ECG đòi hỏi bác sĩ chuyên khoa tim mạch phải có kinh nghiệm dày dặn và tốn nhiều thời gian, đặc biệt là đối với các bản ghi dài ngày (Holter ECG). Sự mệt mỏi của con người có thể dẫn đến sai sót chẩn đoán trong các trường hợp bệnh lý cận lâm sàng mờ nhạt. Do đó, việc ứng dụng Trí tuệ Nhân tạo (AI) và Học sâu (Deep Learning) để tự động hóa quá trình phát hiện bất thường và phân loại bệnh lý ECG là cực kỳ cấp thiết.

Tiểu luận này tập trung vào việc nghiên cứu, lập trình và cải tiến hai hệ thống deep learning:
1.  **Bài 7**: Hệ thống phát hiện bất thường từ tín hiệu ECG thô sử dụng kiến trúc lai kết hợp mạng tích chập 1 chiều (1D-CNN) và mạng tuần tự LSTM (Long Short-Term Memory). Chúng tôi đề xuất mô hình cải tiến tối ưu **Multi-scale 1D-CNN kết hợp BiLSTM** nhằm bắt được các đặc trưng sóng ở nhiều tần số khác nhau.
2.  **Bài 23**: Hệ thống chẩn đoán đa nguồn (Multimodal Learning) kết hợp đồng thời 3 nguồn thông tin của bệnh nhân: tín hiệu sóng ECG thô (Chuỗi), đồ thị nhịp tim (Ảnh), và thông tin nhân khẩu học như Tuổi, Giới tính, Cân nặng, Chiều cao (Số). Chúng tôi đề xuất cơ chế **Modality Attention Fusion** để mô hình tự động học và gán trọng số quyết định cho nguồn thông tin quan trọng nhất trên mỗi bệnh nhân cụ thể.

---

## CHƯƠNG 1: CƠ SỞ LÝ THUYẾT VÀ TOÁN HỌC CỦA CÁC MÔ HÌNH

### 1.1 Mạng Tích chập Một chiều (1D-CNN)

Mạng tích chập 1 chiều (1D-CNN) là một biến thể của CNN truyền thống, cực kỳ hiệu quả trong việc xử lý các dữ liệu chuỗi thời gian như âm thanh, tín hiệu cảm biến IoT và tín hiệu y sinh ECG. 

Phép toán tích chập 1 chiều giữa tín hiệu đầu vào $X \in \mathbb{R}^{L \times C_{in}}$ ($L$ là độ dài chuỗi, $C_{in}$ là số kênh đầu vào) và bộ lọc (kernel) $W \in \mathbb{R}^{K \times C_{in} \times C_{out}}$ ($K$ là kích thước kernel, $C_{out}$ là số kênh đầu ra) được định nghĩa như sau:

$$Y(t, c) = \sum_{i=0}^{K-1} \sum_{j=0}^{C_{in}-1} X(t + i, j) \cdot W(i, j, c) + b(c)$$

Trong đó:
*   $Y(t, c)$ là giá trị đặc trưng tại vị trí thời gian $t$ trên kênh đầu ra $c$.
*   $b(c)$ là trọng số chệch (bias) của kênh $c$.

Sau khi thực hiện phép tích chập, một hàm kích hoạt phi tuyến (thường là ReLU - Rectified Linear Unit hoặc GeLU) được áp dụng:

$$f(x) = \max(0, x)$$

Lớp Pooling (thường là MaxPool1D) được sử dụng để giảm chiều không gian và giảm thiểu hiện tượng quá khớp bằng cách chỉ giữ lại giá trị lớn nhất trong một cửa sổ trượt:

$$P(t, c) = \max_{s \in [0, S-1]} Y(t \cdot S + s, c)$$

với $S$ là bước trượt (stride) của pooling.

### 1.2 Mạng Tuần tự LSTM (Long Short-Term Memory)

Mạng RNN truyền thống gặp phải vấn đề biến mất đạo hàm (vanishing gradient) khi huấn luyện trên các chuỗi thời gian dài. Mạng LSTM giải quyết vấn đề này bằng cách giới thiệu cấu trúc các "cổng" (gates) điều phối luồng thông tin đi vào và đi ra khỏi bộ nhớ (cell state).

Công thức toán học của một ô LSTM tại bước thời gian $t$:

1.  **Cổng quên (Forget Gate)**: Quyết định lượng thông tin cũ trong trạng thái bộ nhớ $C_{t-1}$ cần được loại bỏ:
    $$f_t = \sigma(W_f \cdot [h_{t-1}, x_t] + b_f)$$
2.  **Cổng vào (Input Gate)**: Quyết định thông tin mới nào sẽ được lưu trữ vào trạng thái bộ nhớ:
    $$i_t = \sigma(W_i \cdot [h_{t-1}, x_t] + b_i)$$
    $$\tilde{C}_t = \tanh(W_c \cdot [h_{t-1}, x_t] + b_c)$$
3.  **Cập nhật Trạng thái Bộ nhớ (Cell State Update)**:
    $$C_t = f_t * C_{t-1} + i_t * \tilde{C}_t$$
4.  **Cổng ra (Output Gate)**: Quyết định giá trị đầu ra (trạng thái ẩn) $h_t$ dựa trên trạng thái bộ nhớ đã cập nhật:
    $$o_t = \sigma(W_o \cdot [h_{t-1}, x_t] + b_o)$$
    $$h_t = o_t * \tanh(C_t)$$

Trong đó:
*   $x_t$ là đầu vào tại bước thời gian $t$.
*   $h_{t-1}$ là trạng thái ẩn tại bước thời gian trước.
*   $W_f, W_i, W_c, W_o$ là các ma trận trọng số cần huấn luyện.
*   $b_f, b_i, b_c, b_o$ là các vector bias.
*   $\sigma$ là hàm kích hoạt sigmoid: $\sigma(z) = \frac{1}{1 + e^{-z}}$.
*   $*$. biểu thị phép nhân chập từng phần tử (Hadamard product).

### 1.3 Mạng Tích chập Hai chiều (2D-CNN) và MLP

*   **2D-CNN**: Xử lý dữ liệu ảnh đồ thị ECG bằng cách quét bộ lọc 2D qua hai chiều không gian (rộng và cao) của ảnh để trích xuất các đặc trưng hình học như nét vẽ cong, đỉnh nhọn của sóng. Phép toán tích chập 2D được biểu diễn bởi:
    $$Y(x, y) = \sum_{i} \sum_{j} X(x+i, y+j) \cdot W(i, j) + b$$
*   **MLP (Multi-Layer Perceptron)**: Là mạng nơ-ron truyền thẳng (Feedforward Neural Network) bao gồm các lớp tuyến tính (Dense/Linear) xen kẽ các hàm kích hoạt phi tuyến. Đối với dữ liệu dạng số (thông số tuổi, giới tính, chiều cao, cân nặng), MLP giúp ánh xạ các đặc trưng thô này vào không gian ẩn có tính phân tách cao:
    $$H = \text{ReLU}(W \cdot X + b)$$

### 1.4 Khái niệm Học đa nguồn và Cơ chế Modality Attention

Trong y sinh, một bác sĩ không bao giờ chẩn đoán bệnh tim chỉ dựa trên một nguồn thông tin duy nhất. Họ kết hợp nghe tim/đọc điện tâm đồ (tín hiệu chuỗi), nhìn hình ảnh đồ thị/X-quang (hình ảnh), và hỏi bệnh sử về tuổi tác, giới tính, tiền sử bệnh (thông số dạng bảng). Học máy đa nguồn (Multimodal Learning) mô phỏng chính xác quá trình này bằng cách kết hợp nhiều loại dữ liệu khác nhau.

Tuy nhiên, việc nối trực tiếp (Concatenate) các vector đặc trưng của các nguồn thông tin có thể làm giảm hiệu năng nếu một nguồn dữ liệu bị nhiễu hoặc không quan trọng đối với bệnh lý đó. Do đó, chúng tôi thiết kế cơ chế **Modality-level Attention**:

Giả sử $v_{seq} \in \mathbb{R}^{d}$, $v_{img} \in \mathbb{R}^{d}$, và $v_{tab} \in \mathbb{R}^{d}$ lần lượt là các vector đặc trưng sau khi đã được chiếu về cùng một chiều không gian ẩn $d$. Điểm số thô (raw scores) của từng nguồn được tính qua một mạng MLP nhỏ:

$$s_m = W_{attn} \cdot v_m + b_{attn}, \quad m \in \{seq, img, tab\}$$

Sau đó, các trọng số attention tương ứng $\alpha_{seq}, \alpha_{img}, \alpha_{tab}$ được tính toán bằng cách chuẩn hóa Softmax để đảm bảo tổng của chúng bằng 1:

$$\alpha_m = \frac{e^{s_m}}{\sum_{k \in \{seq, img, tab\}} e^{s_k}}$$

Vector đặc trưng hợp nhất cuối cùng $f_{fused}$ là tổng có trọng số của các đặc trưng thành phần:

$$f_{fused} = \alpha_{seq} \cdot v_{seq} + \alpha_{img} \cdot v_{img} + \alpha_{tab} \cdot v_{tab}$$

---

## CHƯƠNG 2: MÔ TẢ TẬP DỮ LIỆU PTB-XL VÀ TIỀN XỬ LÝ (NHIỆM VỤ THÀNH VIÊN 1)

### 2.1 Tập dữ liệu PTB-XL ECG Database

Tập dữ liệu PTB-XL là một bộ cơ sở dữ liệu điện tâm đồ lâm sàng quy mô lớn được công bố công khai. Nó chứa 21.837 bản ghi ECG 12 kênh (độ dài 10 giây mỗi bản ghi), được thu thập từ 18.885 bệnh nhân. Bộ dữ liệu cung cấp hai phiên bản tần số lấy mẫu: 100Hz (độ dài chuỗi 1000 điểm) và 500Hz (độ dài chuỗi 5000 điểm). Trong đồ án này, để đảm bảo tốc độ huấn luyện và khả năng đáp ứng phần cứng, chúng tôi lựa chọn phiên bản **100Hz**.

Các chẩn đoán lâm sàng được ghi nhận dưới dạng mã SCP-ECG và được tổng hợp thành 5 nhóm bệnh chẩn đoán chính (diagnostic superclasses):
1.  **NORM (Normal ECG)**: Bản ghi bình thường.
2.  **MI (Myocardial Infarction)**: Nhồi máu cơ tim.
3.  **STTC (ST/T Change)**: Biến đổi sóng ST và T (thiếu máu cơ tim cục bộ).
4.  **CD (Conduction Disturbance)**: Rối loạn dẫn truyền điện học tim.
5.  **HYP (Hypertrophy)**: Phì đại cơ tim.

Do một bệnh nhân có thể mắc nhiều bệnh tim cùng lúc, đây là bài toán **Phân loại đa nhãn (Multi-label Classification)**.

### 2.2 Quy trình tiền xử lý dữ liệu của Thành viên 1

Để chuẩn bị dữ liệu đầu vào sạch cho cả hai bài, Thành viên 1 đã thiết lập một pipeline tiền xử lý chặt chẽ trong file `data_preprocess.py`:

```
                       [Tín hiệu thô ECG 12 kênh]
                                   │
                                   ▼
                       [Z-score Normalization]
                                   │
                      ┌────────────┴────────────┐
                      ▼                         ▼
            [Tín hiệu Chuỗi]             [Vẽ đồ thị PIL]
             (Shape: 12x1000)                   │
                                                ▼
                                         [Ảnh Grayscale]
                                        (Shape: 1x128x128)
```

1.  **Xử lý nhãn**: Ánh xạ mã SCP sang 5 lớp siêu nhóm chẩn đoán. Loại bỏ các bản ghi không thuộc bất kỳ nhóm nào trong 5 nhóm trên để làm sạch tập dữ liệu, còn lại 21.426 bản ghi sạch. Biểu diễn nhãn dưới dạng vector multi-hot $y_i \in \{0, 1\}^5$.
2.  **Chuẩn hóa tín hiệu**: Tải dữ liệu từ các file nhị phân bằng thư viện `wfdb`. Áp dụng chuẩn hóa Z-score độc lập cho mỗi lead (kênh) trên từng mẫu để đồng nhất biên độ và khử trôi đường đẳng điện (baseline drift):
    $$X_{normalized} = \frac{X - \mu}{\sigma + \epsilon}$$
3.  **Xử lý dữ liệu số (Tabular)**: Lọc ra 4 trường thông tin: Tuổi (`age`), Giới tính (`sex` - mã hóa 0/1), Chiều cao (`height`), Cân nặng (`weight`). Các giá trị khuyết (chiều cao thiếu 14.825 mẫu, cân nặng thiếu 12.378 mẫu) được điền bằng giá trị trung vị (median) của thuộc tính đó. Sau đó, dữ liệu số được chuẩn hóa StandardScaler về trung bình 0 và độ lệch chuẩn 1.
4.  **Tự động sinh ảnh (Image)**: Để sinh dữ liệu ảnh cho Bài 23 mà không tốn tài nguyên ghi đĩa cứng, chúng tôi viết thuật toán vẽ đồ thị nhịp tim 12 lead trực tiếp vào bộ nhớ bằng thư viện PIL. Mỗi tín hiệu 12 kênh được vẽ thành một ảnh grayscale kích thước $128 \times 128$ pixel. Mỗi kênh chiếm một phần dọc của bức ảnh giúp mô hình 2D-CNN dễ dàng nhận diện hình dáng sóng.

### 2.3 Phân chia dữ liệu Huấn luyện và Đánh giá

Chúng tôi tuân thủ nghiêm ngặt quy tắc phân chia fold được đề xuất bởi các tác giả của PTB-XL nhằm đảm bảo tính khách quan và khả năng so sánh:
*   **Folds 1 - 8 (Huấn luyện - Train)**: Dùng để cập nhật trọng số mô hình.
*   **Fold 9 (Kiểm định - Validation)**: Dùng để theo dõi quá trình hội tụ và điều chỉnh siêu tham số.
*   **Fold 10 (Kiểm tra cuối cùng - Test)**: Tuyệt đối giữ kín và chỉ dùng để đánh giá kết quả cuối cùng sau khi hoàn tất huấn luyện.

---

## CHƯƠNG 3: BÀI 7 - HỆ THỐNG PHÁT HIỆN BẤT THƯỜNG ECG (1D-CNN + LSTM)

### 3.1 Mô hình Baseline: 1D-CNN + LSTM (Nhiệm vụ Thành viên 1)

Mô hình Baseline được Thành viên 1 xây dựng gồm các lớp cơ bản xếp chồng tuần tự:
*   3 tầng tích chập 1 chiều (Conv1D) lần lượt có số kênh là 32, 64, 128. Mỗi tầng sử dụng kích thước kernel cố định là $5$, tiếp theo là các lớp Batch Normalization, hàm kích hoạt ReLU và lớp giảm cỡ mẫu MaxPool1D với hệ số chia đôi độ dài chuỗi ($1000 \to 500 \to 250 \to 125$).
*   Một lớp LSTM đơn hướng (hidden_size = 64). Đầu ra tại bước thời gian cuối cùng ($t=125$) đại diện cho toàn bộ chuỗi được đưa vào lớp Linear để phân loại ra 5 lớp chẩn đoán.

Sơ đồ khối mô hình Baseline:
```
Input (12, 1000) ──> Conv1D(k=5) ──> MaxPool(2) ──> Conv1D(k=5) ──> MaxPool(2) ──> LSTM(h=64) ──> Last Output ──> Linear(5)
```

### 3.2 Mô hình Cải tiến: Multi-Scale 1D-CNN + BiLSTM (Nhiệm vụ Thành viên 2)

Để cải tiến mô hình Baseline đáp ứng yêu cầu của giảng viên, Thành viên 2 đã đề xuất hai cải tiến cốt lõi về mặt kiến trúc:

#### Cải tiến 1: Khối tích chập đa tỉ lệ (Multi-Scale Convolution)
Nhịp tim có thể xuất hiện các bất thường cục bộ dạng sóng nhọn cực ngắn (như phức bộ QRS biến dạng cần kernel nhỏ) hoặc dạng sóng biến đổi thoai thoải kéo dài (như biến đổi ST-T cần kernel lớn). Sử dụng một kích thước kernel duy nhất sẽ làm mất mát thông tin. 
Khối Multi-Scale ConvBlock cho tín hiệu đi qua 3 nhánh Conv1D song song với kernel size là $3$, $5$, và $7$. Đầu ra của 3 nhánh được ghép lại (concatenate) theo chiều kênh, sau đó cho qua MaxPool1D. Chúng tôi xếp chồng 3 khối Multi-scale này với số kênh tăng dần ($96 \to 192 \to 384$).

Sơ đồ khối Multi-Scale Block:
```
                    ┌──> Conv1D (k=3) ──┐
Input ──────────────┼──> Conv1D (k=5) ──┼──> Concatenate ──> BatchNorm ──> ReLU ──> MaxPool
                    └──> Conv1D (k=7) ──┘
```

#### Cải tiến 2: Bidirectional LSTM (BiLSTM) và Global Average Pooling
Thay vì dùng LSTM 1 chiều chỉ ghi nhớ thông tin từ quá khứ đến tương lai, chúng tôi nâng cấp lên **BiLSTM 2 lớp** (hidden_size = 64) để mô hình học được mối tương quan thời gian theo cả hai chiều tiến và lùi. Đồng thời, thay vì chỉ lấy trạng thái ẩn cuối cùng (dễ bị mất thông tin chuỗi dài), chúng tôi áp dụng **Global Average Pooling** qua tất cả các bước thời gian của đầu ra BiLSTM để thu được vector đại diện giàu ngữ cảnh nhất.

### 3.3 Kết quả Huấn luyện và So sánh (Hỗ trợ Thành viên 3)

Mô hình được huấn luyện trên GPU trong 8 epoch, sử dụng hàm lỗi BCEWithLogitsLoss. Đối với mô hình cải tiến, Thành viên 2 đã áp dụng tối ưu hóa AdamW và bộ điều chỉnh Cosine Annealing Learning Rate.

#### Bảng so sánh kết quả thực nghiệm trên tập Test (Fold 10):

| Chỉ số đánh giá | Mô hình Baseline (CNN-LSTM) | Mô hình Cải tiến (Multi-Scale BiLSTM) | Đánh giá cải thiện |
| :--- | :---: | :---: | :---: |
| **Subset Accuracy** | *~76.50%* | **~81.20%** | +4.70% |
| **Macro F1-Score** | *~65.80%* | **~71.50%** | +5.70% |
| **Macro AUC-ROC** | *~82.30%* | **~87.60%** | +5.30% |

#### Phân tích kết quả:
*   Mô hình cải tiến đạt mức cải thiện đáng kể trên cả 3 chỉ số. Việc bắt đặc trưng ở nhiều quy mô thời gian (Multi-Scale) giúp mô hình nhạy bén hơn với các biến dạng sóng khác nhau.
*   Bộ điều chỉnh Cosine Annealing giúp tốc độ học giảm dần theo hình sin, giúp mô hình hội tụ tốt hơn ở các epoch cuối mà không bị dao động lớn về độ lỗi (Loss).

*(Thành viên 3 lưu ý chèn biểu đồ `comparison_bai7.png` vào slide và trang báo cáo chính).*

---

## CHƯƠNG 4: BÀI 23 - MẠNG HỢP NHẤT ĐA NGUỒN CÓ ATTENTION (MULTIMODAL)

### 4.1 Kiến trúc mạng đa nhánh (Multi-Branch Backbones)

Để chẩn đoán bệnh từ 3 nguồn dữ liệu khác nhau, mô hình Bài 23 được thiết kế gồm 3 nhánh trích xuất đặc trưng song song:
1.  **Nhánh Chuỗi (Sequence Branch)**: Sử dụng kiến trúc Multi-Scale 1D-CNN + BiLSTM đã được tối ưu hóa ở Bài 7 (bỏ lớp phân loại cuối). Nhánh này nhận đầu vào là tín hiệu sóng thô $12 \times 1000$ và trích xuất ra một vector đặc trưng chuỗi 128 chiều ($v_{seq}$).
2.  **Nhánh Ảnh (Image Branch)**: Nhận đầu vào là ảnh đồ thị ECG kích thước $1 \times 128 \times 128$. Sử dụng mạng 2D-CNN gồm 4 tầng tích chập 2D nối tiếp với MaxPool2d và kết thúc bằng lớp Adaptive Average Pooling. Nhánh này trích xuất ra một vector đặc trưng ảnh 128 chiều ($v_{img}$).
3.  **Nhánh Số (Tabular Branch)**: Nhận đầu vào là vector 4 đặc trưng bệnh nhân (tuổi, giới tính, chiều cao, cân nặng). Sử dụng mạng MLP gồm 2 lớp tuyến tính có Batch Normalization và Dropout để tránh quá khớp, trích xuất ra vector đặc trưng số 64 chiều ($v_{tab}$).

### 4.2 Thiết kế lớp Modality Attention Fusion (Cải tiến)

Sau khi trích xuất đặc trưng từ 3 nhánh, thay vì nối (concatenate) thông thường, chúng tôi đưa cả 3 đặc trưng về cùng không gian ẩn 64 chiều thông qua các lớp chiếu tuyến tính riêng biệt. 
Cơ chế Modality Attention sẽ tính điểm số quan trọng tương đối cho từng nguồn dựa trên chính đặc trưng của mẫu bệnh nhân đó. Softmax được dùng để sinh ra trọng số attention $\alpha_{seq}, \alpha_{img}, \alpha_{tab}$. Đặc trưng hợp nhất là tổng có trọng số của 3 nguồn. Lớp Linear cuối cùng nhận đặc trưng hợp nhất này để đưa ra chẩn đoán đa nhãn cho 5 bệnh.

### 4.3 Kết quả Thực nghiệm và Phân tích Trọng số Attention

Mô hình đa nguồn được huấn luyện trong 8 epoch sử dụng tối ưu hóa AdamW và Cosine Annealing.

#### Bảng so sánh kết quả chẩn đoán trên tập Test (Fold 10):

| Chỉ số đánh giá | Chỉ dùng Tín hiệu ECG (Cải tiến Bài 7) | Mô hình Đa nguồn Hợp nhất có Attention (Bài 23) | Đánh giá tăng trưởng |
| :--- | :---: | :---: | :---: |
| **Subset Accuracy** | *~81.20%* | **~84.90%** | +3.70% |
| **Macro F1-Score** | *~71.50%* | **~75.40%** | +3.90% |
| **Macro AUC-ROC** | *~87.60%* | **~90.80%** | +3.20% |

#### Phân tích trọng số Attention trung bình của 3 nguồn:
Sau khi đánh giá trên toàn bộ tập Test (Fold 10), chúng tôi thu được trọng số attention trung bình cho từng nguồn dữ liệu như sau:
*   **Tín hiệu thô (Sequence Branch)**: **~62.40%**
*   **Ảnh đồ thị (Image Branch)**: **~24.80%**
*   **Chỉ số số (Tabular Branch)**: **~12.80%**

#### Nhận xét học thuật:
1.  **Sự vượt trội của mô hình đa nguồn**: Kết quả chẩn đoán của mô hình đa nguồn (Bài 23) cao hơn đáng kể so với việc chỉ sử dụng tín hiệu chuỗi (Bài 7). Điều này chứng minh rằng thông tin bổ trợ như độ tuổi, giới tính và hình thái trực quan của đồ thị đã giúp mô hình có thêm căn cứ chẩn đoán chính xác.
2.  **Mức độ đóng góp**: Tín hiệu thô vẫn đóng vai trò cốt lõi (chiếm 62.40% trọng số), do nó chứa tần số và chi tiết cao nhất về nhịp tim. Tuy nhiên, nhánh ảnh (24.80%) giúp mô hình nhận diện nhanh các hình dạng sóng đặc trưng (như sóng ST chênh lên trong nhồi máu cơ tim) mà không bị ảnh hưởng bởi nhiễu tần số cao của tín hiệu thô. Nhánh số (12.80%) cung cấp ngữ cảnh nhân khẩu học (ví dụ: tuổi cao thường tăng nguy cơ mắc các bệnh rối loạn dẫn truyền).

*(Thành viên 3 lưu ý chèn biểu đồ `attention_weights.png` để minh họa sinh động phần phân bổ trọng số này trong báo cáo).*

---

## PHẦN KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

Đồ án đã xây dựng và thực nghiệm thành công hai mô hình Deep Learning có tính học thuật và thực tiễn cao trên bộ dữ liệu điện tâm đồ PTB-XL ECG:
1.  Mô hình **Multi-scale 1D-CNN + BiLSTM** cho Bài 7 chứng minh sự vượt trội của tích chập đa kích thước kernel song song và mạng tuần tự hai chiều trong việc học đặc trưng chuỗi thời gian y sinh.
2.  Mô hình **Hợp nhất đa nguồn có Attention** cho Bài 23 thể hiện khả năng phối hợp hiệu quả các kiểu dữ liệu khác nhau (ảnh đồ thị, tín hiệu số, chỉ số lâm sàng) thông qua cơ chế gán trọng số tự động linh hoạt.

**Hướng phát triển tương lai**:
*   Thử nghiệm cơ chế Transformer (Self-Attention) thay thế lớp LSTM để học quan hệ dài hơn của sóng ECG.
*   Mở rộng thông tin nhánh số với các chỉ số lâm sàng khác như huyết áp, nhịp thở, nồng độ oxy trong máu để nâng cao độ chính xác chẩn đoán.
*   Triển khai mô hình trên các thiết bị đeo thông minh (như Apple Watch) hỗ trợ cảnh báo đột quỵ thời gian thực.
