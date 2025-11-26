# QwenChatbot – AI Assistant with OpenVINO INT8 Acceleration

**QwenChatbot** is a lightweight, high-performance AI chatbot built using the **Qwen causal language model** and **OpenVINO**, capable of running efficiently on CPU with optional **INT8 quantization** for faster inference and lower memory usage. This chatbot is designed for real-time text-based conversations, providing helpful, coherent, and context-aware responses.

---

## Features
- **Context-Aware Conversations:** Maintains chat history to generate relevant responses.  
- **Streaming Output:** Prints responses token by token for real-time interaction.  
- **OpenVINO Integration:** Optimized for CPU inference using OpenVINO runtime.  
- **INT8 Quantization Support:** Optional quantization for faster, lightweight deployment.  
- **Cross-Device Compatible:** Automatically falls back to CPU if GPU is unavailable.  

---

## Installation

### 1. Clone the repository
```bash
git clone https://github.com/your-username/QwenChatbot.git
cd QwenChatbot
```

### 2. Create Virtual Environment
#### Windows
```bash
python -m venv venv
venv\Scripts\activate
```

#### Linux
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

## Usage
Run the chatbot
```bash
python main.py
```