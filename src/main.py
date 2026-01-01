import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import cv2
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
import os
import pickle
import threading

try:
    from ctypes import windll
    windll.shcore.SetProcessDpiAwareness(1)
except Exception:
    pass


class Config:
    IMAGE_SIZE = 224
    EMBED_SIZE = 256
    HIDDEN_SIZE = 512
    NUM_LAYERS = 1
    MAX_SEQ_LENGTH = 20
    MODEL_PATH = 'encoder_decoder_model.pth'
    VOCAB_PATH = 'vocab.pkl'
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class Vocabulary:
    def __init__(self):
        self.word2idx = {}
        self.idx2word = {}
        self.idx = 0

    def add_word(self, word):
        if word not in self.word2idx:
            self.word2idx[word] = self.idx
            self.idx2word[self.idx] = word
            self.idx += 1

    def __len__(self): return len(self.word2idx)


class DecoderRNN(nn.Module):
    def __init__(self, embed_size, hidden_size, vocab_size, num_layers):
        super(DecoderRNN, self).__init__()
        self.video_linear = nn.Linear(2048, embed_size)
        self.bn = nn.BatchNorm1d(embed_size)
        self.embed = nn.Embedding(vocab_size, embed_size)
        self.lstm = nn.LSTM(embed_size, hidden_size, num_layers, batch_first=True)
        self.linear = nn.Linear(hidden_size, vocab_size)

    def sample(self, features):
        sampled_ids = []
        inputs = self.bn(self.video_linear(features)).unsqueeze(1)
        states = None
        for _ in range(Config.MAX_SEQ_LENGTH):
            hiddens, states = self.lstm(inputs, states)
            outputs = self.linear(hiddens.squeeze(1))
            _, predicted = outputs.max(1)
            sampled_ids.append(predicted.item())
            inputs = self.embed(predicted).unsqueeze(1)
        return sampled_ids


class CaptionService:
    def __init__(self):
        self.device = Config.DEVICE

        if os.path.exists(Config.VOCAB_PATH):
            with open(Config.VOCAB_PATH, 'rb') as f:
                self.vocab = pickle.load(f)
        else:
            self.vocab = Vocabulary()
            self.vocab.add_word('<start>')
            self.vocab.add_word('<end>')

        print("Đang load ResNet...")
        resnet = models.resnet50(pretrained=True)
        modules = list(resnet.children())[:-1]
        self.encoder = nn.Sequential(*modules).to(self.device)
        self.encoder.eval()

        print("Đang load Decoder...")
        self.decoder = DecoderRNN(Config.EMBED_SIZE, Config.HIDDEN_SIZE, len(self.vocab), Config.NUM_LAYERS).to(
            self.device)
        if os.path.exists(Config.MODEL_PATH):
            self.decoder.load_state_dict(torch.load(Config.MODEL_PATH, map_location=self.device))
        self.decoder.eval()

        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((Config.IMAGE_SIZE, Config.IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def process_video(self, video_path):
        cap = cv2.VideoCapture(video_path)
        frames = []
        count = 0
        while cap.isOpened() and count < 300:
            ret, frame = cap.read()
            if not ret: break
            if count % 10 == 0:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame)
            count += 1
        cap.release()

        if not frames: return "Lỗi đọc video"

        step = max(1, len(frames) // 15)
        selected_frames = [frames[min(i * step, len(frames) - 1)] for i in range(15)]

        input_tensor = torch.stack([self.transform(f) for f in selected_frames]).to(self.device)
        with torch.no_grad():
            features = self.encoder(input_tensor)
            features = features.reshape(features.shape[0], -1)
            feature_mean = torch.mean(features, dim=0).unsqueeze(0)

        generated_ids = self.decoder.sample(feature_mean)
        words = []
        for word_id in generated_ids:
            word = self.vocab.idx2word[word_id]
            if word == '<end>': break
            if word != '<start>': words.append(word)
        return ' '.join(words)


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Hệ thống mô tả hành động trong video")
        self.geometry("1200x800")  #
        self.configure(bg="#f5f5f5")

        self.service = CaptionService()
        self.video_path = None
        self.cap = None
        self.is_playing = False

        self._setup_ui()

    def _setup_ui(self):
        lbl_title = tk.Label(self, text="MÔ TẢ HÀNH ĐỘNG TRONG VIDEO ", font=("Segoe UI", 20, "bold"), bg="#f5f5f5", fg="#333")
        lbl_title.pack(pady=15)

        self.canvas_width = 500
        self.canvas_height = 350
        self.canvas = tk.Canvas(self, width=self.canvas_width, height=self.canvas_height, bg="black")
        self.canvas.pack(pady=10)

        self.canvas_text = self.canvas.create_text(250, 175, text="Chưa chọn video", fill="white", font=("Arial", 14))

        btn_frame = tk.Frame(self, bg="#f5f5f5")
        btn_frame.pack(pady=15)

        btn_style = {"font": ("Segoe UI", 11), "padx": 15, "pady": 8, "bd": 0, "cursor": "hand2"}

        btn_select = tk.Button(btn_frame, text="📂 Chọn Video", command=self.select_video, bg="#2ecc71", fg="white",
                               **btn_style)
        btn_select.pack(side=tk.LEFT, padx=10)

        btn_run = tk.Button(btn_frame, text="✨ Sinh Mô tả", command=self.generate, bg="#3498db", fg="white",
                            **btn_style)
        btn_run.pack(side=tk.LEFT, padx=10)

        lbl_result_title = tk.Label(self, text="Kết quả phân tích:", bg="#f5f5f5", font=("Segoe UI", 12, "bold"),
                                    fg="#555")
        lbl_result_title.pack(pady=(10, 5))

        self.txt_result = tk.Text(self, height=4, width=60, font=("Segoe UI", 13), fg="#2c3e50", padx=10, pady=10,
                                  relief="flat", bd=1)
        self.txt_result.pack()

    def select_video(self):
        path = filedialog.askopenfilename(filetypes=[("Video files", "*.mp4 *.avi *.mkv *.mov")])
        if path:
            self.video_path = path
            self.txt_result.delete(1.0, tk.END)
            self.txt_result.insert(tk.END, f"Đã tải: {os.path.basename(path)}\nĐang phát video...")

            if self.cap is not None:
                self.cap.release()

            self.cap = cv2.VideoCapture(path)
            self.is_playing = True
            self._play_loop()

    def _play_loop(self):
        if self.is_playing and self.cap is not None:
            ret, frame = self.cap.read()

            if ret:
                frame = cv2.resize(frame, (self.canvas_width, self.canvas_height))
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                self.photo = ImageTk.PhotoImage(image=Image.fromarray(frame))

                self.canvas.create_image(0, 0, image=self.photo, anchor=tk.NW)

                fps = self.cap.get(cv2.CAP_PROP_FPS)
                delay = int(1000 / fps) if fps > 0 else 30

                self.after(delay, self._play_loop)
            else:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self.after(10, self._play_loop)

    def generate(self):
        if not self.video_path:
            messagebox.showwarning("Cảnh báo", "Vui lòng chọn video trước!")
            return

        self.txt_result.delete(1.0, tk.END)
        self.txt_result.insert(tk.END, "⏳ Đang phân tích video... Vui lòng đợi.")
        self.update()

        threading.Thread(target=self._run_inference).start()

    def _run_inference(self):
        try:
            caption = self.service.process_video(self.video_path)
            self.txt_result.delete(1.0, tk.END)
            self.txt_result.insert(tk.END, caption)
        except Exception as e:
            self.txt_result.delete(1.0, tk.END)
            self.txt_result.insert(tk.END, f"Lỗi: {str(e)}")

    def destroy(self):
        if self.cap:
            self.cap.release()
        super().destroy()


if __name__ == "__main__":
    app = App()
    app.mainloop()
