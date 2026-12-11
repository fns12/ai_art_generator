# 🎨 AI Art Generator

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white&style=for-the-badge)
![Gradio](https://img.shields.io/badge/UI-Gradio-F97316?style=for-the-badge)
![Diffusers](https://img.shields.io/badge/🤗%20Diffusers-Stable%20Diffusion-FFD21E?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)

A text-to-image web app built with **Stable Diffusion v1.5** and **Gradio**. Describe a scene, choose an art style and colour scheme, pick an image size, and generate an original artwork in seconds.

---

## ✨ Features

- **✍️ Custom prompts**: describe any scene you like.
- **🖌️ Art styles**: Realistic, Anime, Watercolor, Cyberpunk, Sketch.
- **🎨 Colour scheme control**: name one or more colours, or leave it blank and let the model decide.
- **📐 Image sizes**: 256, 512, or 768 px (square).
- **🎲 Surprise Me**: fills in a random creative prompt when you need inspiration.

---

## ⚙️ How It Works

Your prompt is combined with the chosen style and colours into a single prompt:

```
"<your prompt>, style: <style>, color scheme: <colors>"
```

This is passed to the Hugging Face `StableDiffusionPipeline`, which runs on GPU when one is available.

---

## 🚀 Getting Started

```bash
git clone https://github.com/fns12/ai_art_generator.git
cd ai_art_generator

pip install -r requirements.txt
python app.py
```

Gradio prints a local URL (usually `http://127.0.0.1:7860`). Open it in your browser.

The model weights (~4 GB) download automatically from Hugging Face the first time you run the app.

---

## 📝 Notes

- **A CUDA GPU is strongly recommended.** The pipeline loads in `float16`, which is meant for GPU. On CPU, change `torch_dtype` to `torch.float32` and expect slow generation.
- If the model ID `runwayml/stable-diffusion-v1-5` no longer resolves on Hugging Face, swap it for the community mirror `stable-diffusion-v1-5/stable-diffusion-v1-5` in `app.py`.
- Works well on **Google Colab** (free T4 GPU) or **Hugging Face Spaces**.

---

## 📂 Project Structure

```
ai_art_generator/
├── app.py             # Gradio UI + Stable Diffusion pipeline
├── requirements.txt   # gradio, torch, diffusers, transformers, accelerate, safetensors
└── LICENSE
```

---

## 🛠️ Tech Stack

- **Stable Diffusion v1.5** via 🤗 **Diffusers**
- **PyTorch**
- **Gradio**: web UI

---

## 📜 License

MIT. See [LICENSE](LICENSE).
