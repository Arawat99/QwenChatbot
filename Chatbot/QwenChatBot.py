from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
from optimum.intel.openvino import OVModelForCausalLM
from auto_build_cython import ensure_cython_built
from optimum.intel import OVQuantizer
from openvino.runtime import Core
from threading import Thread
import warnings
import shutil
import sys
import os


# Uncomment the following lines for Cython optimized generation
# ensure_cython_built()
# from optimize.fastllm import fast_generate

ie = Core()
ie.set_property({"CPU_THREADS_NUM": 3})
warnings.filterwarnings("ignore")


class QwenChatbot:
    def __init__(self, model_name, device="AUTO", cache_dir="./Model/Qwen", use_int8=False):
        print("Loading model...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir)
        os.makedirs(cache_dir, exist_ok=True)

        device_to_use = device
        try:
            if use_int8:
                # Step 1: Load FP32 model
                fp32_model_dir = os.path.join(cache_dir, "fp32_model")
                os.makedirs(fp32_model_dir, exist_ok=True)
                fp32_model = OVModelForCausalLM.from_pretrained(
                    model_name,
                    export=True,
                    device="CPU",
                    cache_dir=fp32_model_dir,
                    ov_config={"CACHE_DIR": os.path.join(fp32_model_dir, "compiled_cache")}
                )
                
                # Step 2: Quantize to INT8
                quantized_model_dir = os.path.join(cache_dir, "int8_model")
                os.makedirs(quantized_model_dir, exist_ok=True)
                quantizer = OVQuantizer(fp32_model)
                quantizer.quantize(
                save_directory=quantized_model_dir,
                subset_size=300        # number of calibration samples
                )
                print("INT8 quantization done.")
                
                # Step 3: Load INT8 model
                self.model = OVModelForCausalLM.from_pretrained(
                    quantized_model_dir,
                    export=False,
                    device=device_to_use,
                    ov_config={
                        "CACHE_DIR": os.path.join(quantized_model_dir, "compiled_cache"),
                        "PERFORMANCE_HINT": "LATENCY"
                    }
                )
            else:
                self.model = OVModelForCausalLM.from_pretrained(
                    model_name,
                    export=True,
                    device=device_to_use,
                    cache_dir=cache_dir,
                    ov_config={
                        "CACHE_DIR": os.path.join(cache_dir, "compiled_cache"),
                        "PERFORMANCE_HINT": "LATENCY"
                    }
                )

        except RuntimeError as e:
            print(f"⚠️ Failed to load on {device_to_use}: {e}")
            print("Cleaning cache and retrying on CPU...")
            if os.path.exists(cache_dir):
                shutil.rmtree(cache_dir)
            os.makedirs(cache_dir, exist_ok=True)
            device_to_use = "CPU"
            self.model = OVModelForCausalLM.from_pretrained(
                model_name,
                export=True,
                device=device_to_use,
                cache_dir=cache_dir,
                ov_config={
                    "CACHE_DIR": os.path.join(cache_dir, "compiled_cache"),
                    "PERFORMANCE_HINT": "LATENCY"
                }
            )

        self.history = []
        print(f"Model loaded and ready (device: {device_to_use}).")
        self.warm_up_model()

    def warm_up_model(self):
        dummy_input = self.tokenizer("Hello", return_tensors="pt")
        _ = self.model.generate(**dummy_input, max_new_tokens=1)

    def generate_response(self, user_input, max_new_tokens=200, delay=0.01):

        self.history.append({"role": "system", "content": "You are Qwen, a helpful AI assistant."})
        self.history.append({"role": "user", "content": user_input})

        inputs = self.tokenizer.apply_chat_template(
            self.history,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt"
        )

        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)


        thread = Thread(
            target=self.model.generate,
            kwargs=dict(
                **inputs,
                streamer=streamer,
                max_new_tokens=max_new_tokens,
                temperature=0.7,
                top_p=0.9,
                repetition_penalty=1.1,
            ),
        )
        thread.start()

        response_text = "AI: "
        buffer = ""
        for token in streamer:
            buffer += token
            if len(buffer) > 3:
                sys.stdout.write(buffer)
                sys.stdout.flush()
                response_text += buffer
                buffer = ""
        if buffer:
            sys.stdout.write(buffer)
            sys.stdout.flush()
            response_text += buffer

        thread.join()

        self.history.append({"role": "assistant", "content": response_text})
        print()

        return response_text
