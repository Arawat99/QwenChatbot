# fastllm.pyx
import openvino.runtime as ov
import numpy as np
cimport numpy as np

def fast_generate(model_xml: str, input_ids: list, int max_new_tokens):
    core = ov.Core()
    model = core.compile_model(model_xml, "CPU")
    infer_request = model.create_infer_request()

    cdef list tokens = input_ids[:]

    for i in range(max_new_tokens):
        input_array = np.array(tokens, dtype=np.int64).reshape(1, -1)

        infer_request.set_input_tensor(input_array)
        infer_request.infer()

        output = infer_request.get_output_tensor().data
        logits = np.array(output)

        next_token = int(np.argmax(logits))
        tokens.append(next_token)

        if next_token == 151643:
            break

    return tokens
