# 🎯 VisionAI Segmentation Studio

An interactive computer-vision app that **detects objects with YOLOv8 and cuts them out pixel-perfectly with Meta's Segment Anything Model (SAM)**. Upload a photo, then highlight objects, blur the background, or remove it entirely.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Zulaikha955/VisionAI-Segmentation-Studio/blob/main/VisionAI_Colab.ipynb)

<img width="950" height="436" alt="image" src="https://github.com/user-attachments/assets/25059bda-efc7-4f3e-9311-739102e48a2d" />
<img width="944" height="433" alt="image" src="https://github.com/user-attachments/assets/acb34242-61e0-48a6-b556-9f3f5254c21c" />
<img width="929" height="379" alt="image" src="https://github.com/user-attachments/assets/26a994f4-80a8-4c85-9580-e00a76dd3197" />


---

## ✨ Features

- **Three processing modes**
  - **Segmentation Overlay:** coloured masks, bounding boxes and labels for every detected object
  - **Blur Background:** portrait-style blur outside the detected objects, with adjustable strength
  - **Remove Background:** transparent PNG with only the detected objects kept
- **Zero-shot segmentation:** SAM produces precise masks for any object YOLOv8 finds, without extra training
- **Real-time analytics:** object count, processing time, average confidence and a per-object breakdown
- **Fast mode switching:** detection and segmentation results are cached per image, so switching modes or moving sliders is instant
- **One-click download** of the processed image
- **GPU-aware:** uses CUDA automatically when available, and falls back to CPU otherwise

## 🧠 How It Works

```
Image ──► YOLOv8 ──► bounding boxes + labels
                          │
                          ▼
              SAM (box prompts) ──► one precise mask per object
                          │
                          ▼
        Overlay  /  Background blur  /  Background removal
```

YOLOv8 finds **what** is in the image and **where**. Each bounding box is then passed to SAM as a prompt, and SAM returns the exact pixel mask for that object. Combining a fast detector with a promptable segmentation model gives accurate cut-outs without training a segmentation model yourself.

## 🛠️ Tech Stack

| Area | Tools |
|---|---|
| Object detection | Ultralytics YOLOv8 (`yolov8n`) |
| Segmentation | Meta Segment Anything (SAM, ViT-B) |
| Deep learning | PyTorch |
| Image processing | OpenCV, NumPy, Pillow |
| Interface | Streamlit |

## 🚀 Run It

### Option 1: Google Colab (easiest, free GPU)

Click **Open in Colab** above, set `Runtime → Change runtime type → T4 GPU`, and run the cells in order. The notebook installs everything, downloads the SAM model and gives you a link to the app.

### Option 2: Locally

```bash
git clone https://github.com/Zulaikha955/VisionAI-Segmentation-Studio.git
cd VisionAI-Segmentation-Studio
pip install -r requirements.txt
```

Download the SAM checkpoint (about 375 MB) into the project folder:

```bash
curl -L -o sam_vit_b_01ec64.pth https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth
```

Then start the app:

```bash
streamlit run app.py
```

The YOLOv8 weights (`yolov8n.pt`) download automatically on first run. Model files are not stored in this repo because of their size.

## 📁 Project Structure

```
VisionAI-Segmentation-Studio/
├── app.py                 # Streamlit app: detection, segmentation and rendering modes
├── VisionAI_Colab.ipynb   # one-click notebook to run the app on a free Colab GPU
├── requirements.txt
└── README.md
```

## 🔮 Future Improvements

- Click-to-segment: let users pick objects with a point or box prompt
- Filter by object class (for example, only people)
- Video and webcam support
- Swap in SAM 2 or a lighter model for faster CPU inference

## 👩‍💻 Author

**Zulaikha Ghaffar**, BS Artificial Intelligence, COMSATS University Islamabad
[GitHub](https://github.com/Zulaikha955) · [LinkedIn](https://linkedin.com/in/zulaikha-ghaffar-18462035b)
