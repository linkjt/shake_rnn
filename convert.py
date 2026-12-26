import json
import math
import struct

from tivars import TIAppVar, TI_84PCE


MODEL_TAG = b"RNNWEIGHTS"
MAX_MODEL_DIMENSION = 128


def pack_float_array(name, values, expected_length):
    if len(values) != expected_length:
        raise ValueError(
            f"{name} has {len(values)} values; expected {expected_length}"
        )

    floats = [float(value) for value in values]
    if not all(math.isfinite(value) for value in floats):
        raise ValueError(f"{name} contains a non-finite value")

    return struct.pack(f"<{expected_length}f", *floats)


with open("model.json", encoding="utf-8") as model_file:
    data = json.load(model_file)

vocab = data["vocab"]
vocab_size = len(vocab)
hidden_size = data["hidden_size"]

if not 0 < vocab_size <= MAX_MODEL_DIMENSION:
    raise ValueError(f"vocab_size must be between 1 and {MAX_MODEL_DIMENSION}")
if not 0 < hidden_size <= MAX_MODEL_DIMENSION:
    raise ValueError(f"hidden_size must be between 1 and {MAX_MODEL_DIMENSION}")
if any(not isinstance(char, str) or len(char) != 1 or not char.isascii() for char in vocab):
    raise ValueError("vocab must contain single-byte ASCII characters")
if len(set(vocab)) != vocab_size:
    raise ValueError("vocab must not contain duplicate characters")

payload = bytearray(MODEL_TAG)
payload.extend(struct.pack("<II", vocab_size, hidden_size))
payload.extend("".join(vocab).encode("ascii"))
payload.extend(pack_float_array("wxh", data["wxh"], hidden_size * vocab_size))
payload.extend(pack_float_array("whh", data["whh"], hidden_size * hidden_size))
payload.extend(pack_float_array("why", data["why"], vocab_size * hidden_size))
payload.extend(pack_float_array("bh", data["bh"], hidden_size))
payload.extend(pack_float_array("by", data["by"], vocab_size))

model_appvar = TIAppVar(name="SHAKE", data=bytes(payload))
model_appvar.save("SHAKE.8xv", model=TI_84PCE)
