from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
from optimum.intel.openvino import OVModelForCausalLM
from optimum.intel import OVQuantizer
from openvino.runtime import Core
from threading import Thread
import sys
import os


ie = Core()
ie.set_property({"CPU_THREADS_NUM": 3})  # Adjust to your CPU cores


class LlamaChatbot:
    def __init__(self, model_name="meta-llama/Llama-3.2-1B-Instruct", export=True, device="AUTO", cache_dir="Model/Llama3.2"):
        print("Loading model...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir)

        # Path for INT8 quantized model
        int8_dir = os.path.join(cache_dir, "int8")

        # Load existing INT8 model if available
        if os.path.exists(int8_dir):
            print("Found existing INT8 model. Loading...")
            self.model = OVModelForCausalLM.from_pretrained(
                int8_dir,
                device=device,
                cache_dir=cache_dir,
                ov_config={
                    "CACHE_DIR": os.path.join(cache_dir, "compiled_cache"),
                    "PERFORMANCE_HINT": "LATENCY",
                    "INFERENCE_PRECISION_HINT": "INT8"
                }
            )
        else:
            print("Loading base FP16 model for quantization...")
            base_model = OVModelForCausalLM.from_pretrained(
                model_name,
                export=export,
                device=device,
                cache_dir=cache_dir,
                ov_config={
                    "CACHE_DIR": os.path.join(cache_dir, "compiled_cache"),
                    "PERFORMANCE_HINT": "LATENCY"
                }
            )

            print("Quantizing model to INT8 precision (this may take several minutes)...")
            quantizer = OVQuantizer.from_pretrained(base_model)
            quantizer.quantize(save_directory=int8_dir)

            print("Loading newly quantized INT8 model...")
            self.model = OVModelForCausalLM.from_pretrained(
                int8_dir,
                device=device,
                cache_dir=cache_dir,
                ov_config={
                    "CACHE_DIR": os.path.join(cache_dir, "compiled_cache"),
                    "PERFORMANCE_HINT": "LATENCY"
                }
            )

        self.history = []
        print("Model loaded and ready (INT8 optimized).")
        self.warm_up_model()

    def warm_up_model(self):
        dummy_input = self.tokenizer("Hello", return_tensors="pt")
        _ = self.model.generate(**dummy_input, max_new_tokens=1)

    def generate_response(self, user_input, max_new_tokens=120):
        self.history.append({"role": "user", "content": user_input})

        try:
            # Llama-3.2-Instruct includes a chat template, so this works fine:
            inputs = self.tokenizer.apply_chat_template(
                self.history,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt"
            )
        except Exception:
            # fallback for models without chat_template
            prompt = "\n".join([f"{m['role']}: {m['content']}" for m in self.history]) + "\nassistant:"
            inputs = self.tokenizer(prompt, return_tensors="pt")

        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)

        thread = Thread(
            target=self.model.generate,
            kwargs=dict(
                **inputs,
                streamer=streamer,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                repetition_penalty=1.1
            ),
        )
        thread.start()

        response_text = ""
        buffer = ""
        for token in streamer:
            buffer += token
            if len(buffer) > 5:
                sys.stdout.write(buffer)
                sys.stdout.flush()
                response_text += buffer
                buffer = ""
        if buffer:
            sys.stdout.write(buffer)
            sys.stdout.flush()
            response_text += buffer

        thread.join()
        print()

        self.history.append({"role": "assistant", "content": response_text})
        return response_text

