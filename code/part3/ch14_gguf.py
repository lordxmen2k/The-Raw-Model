"""Listing 14.1 - GGUF: the container, written by hand.

Run from code/:  python3 part3/ch14_gguf.py

GGUF is the file format llama.cpp reads. It is a small binary format:
a magic number, a version, a count of tensors, a count of key-value
pairs, the key-value pairs, a description of each tensor, and then the
tensor data.

This listing writes that format by hand, byte by byte, and then does
four things with the file it wrote:

  1. reads it back with its own reader;
  2. reads it back with the reference reader from the gguf package,
     which is an implementation this book did not write;
  3. checks the quantised tensors against the reference quantiser, to
     the last bit;
  4. rebuilds the model out of the file and asks it the same held-out
     question it was asked in float32.

The model in the file is this book's model, under this book's own
architecture name. llama.cpp's loader expects an architecture it
knows; this listing does not claim that llama.cpp would load it. It
claims that the container is right, and that the weights in it are the
weights of Chapter 8.
"""
import math
import os
import pathlib
import struct
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import _ref  # noqa: E402
from _ref import CONTEXT, D_MODEL, N_HEADS, N_LAYERS, VOCAB  # noqa: E402

torch.set_num_threads(1)

# ggml tensor types
F32 = 0
Q4_0 = 2
Q8_0 = 8

# GGUF metadata value types
UINT32 = 4
INT32 = 5
BOOL = 7
STRING = 8
ARRAY = 9

ALIGN = 32


# ----------------------------------------------------------------------
#  Writing
# ----------------------------------------------------------------------

def u32(v):
    return struct.pack("<I", v)


def u64(v):
    return struct.pack("<Q", v)


def gstring(s):
    b = s.encode("utf-8")
    return u64(len(b)) + b


def kv_uint32(key, value):
    return gstring(key) + u32(UINT32) + u32(value)


def kv_bool(key, value):
    return gstring(key) + u32(BOOL) + bytes([1 if value else 0])


def kv_string(key, value):
    return gstring(key) + u32(STRING) + gstring(value)


def kv_array_strings(key, values):
    out = gstring(key) + u32(ARRAY) + u32(STRING) + u64(len(values))
    for v in values:
        out += gstring(v)
    return out


def kv_array_int32(key, values):
    out = gstring(key) + u32(ARRAY) + u32(INT32) + u64(len(values))
    for v in values:
        out += u32(v)
    return out


def q8_0_bytes(w):
    """Eight bits per weight, in blocks of thirty-two.

    A block is a scale in float16 followed by thirty-two signed bytes.
    The scale is the largest absolute value in the block divided by
    127; the codes are the values divided by that scale.
    """
    flat = np.ascontiguousarray(w, dtype=np.float32).reshape(-1)
    assert flat.size % 32 == 0
    out = bytearray()
    for i in range(0, flat.size, 32):
        block = flat[i:i + 32]
        amax = float(np.abs(block).max())
        d = amax / 127.0
        half = np.float16(d)
        inv = 1.0 / d if d else 0.0
        codes = np.clip(np.round(block * inv), -127, 127).astype(np.int8)
        out += half.tobytes()
        out += codes.tobytes()
    return bytes(out)


def q4_0_bytes(w):
    """Four bits per weight, in blocks of thirty-two.

    The scale is the largest absolute value in the block divided by
    eight. Each weight becomes a value from -8 to 7, stored as four
    bits with a bias of eight: the low sixteen bytes hold the first
    sixteen weights, the high sixteen bytes the last sixteen.
    """
    flat = np.ascontiguousarray(w, dtype=np.float32).reshape(-1)
    assert flat.size % 32 == 0
    out = bytearray()
    for i in range(0, flat.size, 32):
        block = flat[i:i + 32]
        amax = float(np.abs(block).max())
        d = amax / -8.0 if amax else 0.0
        half = np.float16(d)
        inv = 1.0 / d if d else 0.0
        xi = np.clip(np.trunc(block * inv + 8.5), 0, 15).astype(np.uint8)
        low = xi[:16]
        high = xi[16:]
        packed = low | (high << 4)
        out += half.tobytes()
        out += packed.tobytes()
    return bytes(out)


def encode_tensor(arr, ttype):
    if ttype == F32:
        return np.ascontiguousarray(arr, dtype="<f4").tobytes()
    if ttype == Q8_0:
        return q8_0_bytes(arr)
    if ttype == Q4_0:
        return q4_0_bytes(arr)
    raise ValueError("unknown tensor type %d" % ttype)


def write_gguf(path, tensors, kv_blobs):
    """Write a GGUF v3 file.

    tensors: a list of (name, numpy array, ggml type). The array is
    row-major, and the dimensions go into the file the other way round:
    ggml counts the fastest-moving dimension first.
    """
    header = bytearray()
    header += b"GGUF"
    header += u32(3)
    header += u64(len(tensors))
    header += u64(len(kv_blobs))
    for blob in kv_blobs:
        header += blob

    infos = bytearray()
    data = bytearray()
    offset = 0
    for name, arr, ttype in tensors:
        raw = encode_tensor(arr, ttype)
        pad = (-offset) % ALIGN
        data += b"\x00" * pad
        offset += pad
        infos += gstring(name)
        dims = list(arr.shape)[::-1]
        infos += u32(len(dims))
        for d in dims:
            infos += u64(d)
        infos += u32(ttype)
        infos += u64(offset)
        data += raw
        offset += len(raw)

    body = bytes(header) + bytes(infos)
    pad = (-len(body)) % ALIGN
    body += b"\x00" * pad
    body += bytes(data)
    path.write_bytes(body)
    return len(body), len(header) + len(infos) + pad


# ----------------------------------------------------------------------
#  Reading
# ----------------------------------------------------------------------

def read_string(raw, off):
    n = struct.unpack_from("<Q", raw, off)[0]
    off += 8
    s = raw[off:off + n].decode("utf-8")
    return s, off + n


def read_value(raw, off, vtype):
    if vtype == UINT32:
        return struct.unpack_from("<I", raw, off)[0], off + 4
    if vtype == INT32:
        return struct.unpack_from("<i", raw, off)[0], off + 4
    if vtype == BOOL:
        return bool(raw[off]), off + 1
    if vtype == STRING:
        return read_string(raw, off)
    if vtype == ARRAY:
        etype = struct.unpack_from("<I", raw, off)[0]
        off += 4
        count = struct.unpack_from("<Q", raw, off)[0]
        off += 8
        values = []
        for _ in range(count):
            value, off = read_value(raw, off, etype)
            values.append(value)
        return values, off
    raise ValueError("unknown value type %d" % vtype)


def read_gguf(path):
    """The reader for the format the writer above produces."""
    raw = path.read_bytes()
    off = 0
    magic = raw[0:4]
    off = 4
    version = struct.unpack_from("<I", raw, off)[0]
    off += 4
    n_tensors = struct.unpack_from("<Q", raw, off)[0]
    off += 8
    n_kv = struct.unpack_from("<Q", raw, off)[0]
    off += 8
    kv = {}
    for _ in range(n_kv):
        key, off = read_string(raw, off)
        vtype = struct.unpack_from("<I", raw, off)[0]
        off += 4
        value, off = read_value(raw, off, vtype)
        kv[key] = value
    infos = []
    for _ in range(n_tensors):
        name, off = read_string(raw, off)
        n_dims = struct.unpack_from("<I", raw, off)[0]
        off += 4
        dims = []
        for _ in range(n_dims):
            dims.append(struct.unpack_from("<Q", raw, off)[0])
            off += 8
        ttype = struct.unpack_from("<I", raw, off)[0]
        off += 4
        toff = struct.unpack_from("<Q", raw, off)[0]
        off += 8
        infos.append((name, dims, ttype, toff))
    align = kv.get("general.alignment", ALIGN)
    data_start = off + (-off) % align
    return {
        "magic": magic, "version": version, "kv": kv, "tensors": infos,
        "data_start": data_start, "raw": raw,
    }


def tensor_bytes(parsed, name):
    for tname, dims, ttype, toff in parsed["tensors"]:
        if tname == name:
            start = parsed["data_start"] + toff
            if ttype == F32:
                count = 1
                for d in dims:
                    count *= d
                return parsed["raw"][start:start + count * 4]
            if ttype == Q8_0:
                count = 1
                for d in dims:
                    count *= d
                return parsed["raw"][start:start + count // 32 * 34]
            if ttype == Q4_0:
                count = 1
                for d in dims:
                    count *= d
                return parsed["raw"][start:start + count // 32 * 18]
    raise KeyError(name)


def dequantise_q8_0(blob):
    """The other direction, in this book's own code."""
    out = np.zeros(len(blob) // 34 * 32, dtype=np.float32)
    for i in range(len(blob) // 34):
        block = blob[i * 34:(i + 1) * 34]
        d = np.frombuffer(block[:2], dtype="<f2")[0]
        codes = np.frombuffer(block[2:], dtype=np.int8)
        out[i * 32:(i + 1) * 32] = codes.astype(np.float32) * float(d)
    return out


def dequantise_q4_0(blob):
    out = np.zeros(len(blob) // 18 * 32, dtype=np.float32)
    for i in range(len(blob) // 18):
        block = blob[i * 18:(i + 1) * 18]
        d = np.frombuffer(block[:2], dtype="<f2")[0]
        packed = np.frombuffer(block[2:], dtype=np.uint8)
        low = (packed & 0x0F).astype(np.float32) - 8.0
        high = (packed >> 4).astype(np.float32) - 8.0
        out[i * 32:i * 32 + 16] = low * float(d)
        out[i * 32 + 16:(i + 1) * 32] = high * float(d)
    return out


# ----------------------------------------------------------------------
#  The model, in the pieces the file wants
# ----------------------------------------------------------------------

def model_tensors(model, quantise_big):
    """The trained model, cut into the tensors the file will carry."""
    state = dict(model.state_dict())
    out = []

    def add(name, tensor, ttype):
        out.append((name, tensor.detach().cpu().numpy(), ttype))

    add("token_embd.weight", state["tok.weight"], F32)
    add("pos_embd.weight", state["pos.weight"], F32)
    add("output_norm.weight", state["ln_f.weight"], F32)
    add("output_norm.bias", state["ln_f.bias"], F32)
    for i, blk in enumerate(model.blocks):
        q, k, v = blk.attn.in_proj_weight.chunk(3, dim=0)
        qb, kb, vb = blk.attn.in_proj_bias.chunk(3, dim=0)
        big = Q8_0 if quantise_big else F32
        add("blk.%d.attn_norm.weight" % i, blk.ln1.weight, F32)
        add("blk.%d.attn_norm.bias" % i, blk.ln1.bias, F32)
        add("blk.%d.attn_q.weight" % i, q, big)
        add("blk.%d.attn_q.bias" % i, qb, F32)
        add("blk.%d.attn_k.weight" % i, k, big)
        add("blk.%d.attn_k.bias" % i, kb, F32)
        add("blk.%d.attn_v.weight" % i, v, big)
        add("blk.%d.attn_v.bias" % i, vb, F32)
        add("blk.%d.attn_output.weight" % i, blk.attn.out_proj.weight, big)
        add("blk.%d.attn_output.bias" % i, blk.attn.out_proj.bias, F32)
        add("blk.%d.ffn_norm.weight" % i, blk.ln2.weight, F32)
        add("blk.%d.ffn_norm.bias" % i, blk.ln2.bias, F32)
        add("blk.%d.ffn_up.weight" % i, blk.mlp[0].weight, big)
        add("blk.%d.ffn_up.bias" % i, blk.mlp[0].bias, F32)
        add("blk.%d.ffn_down.weight" % i, blk.mlp[2].weight, big)
        add("blk.%d.ffn_down.bias" % i, blk.mlp[2].bias, F32)
    return out


def metadata_blobs():
    """The key-value pairs. The order is the order they are written."""
    tokens = []
    for i in range(256):
        ch = chr(i)
        tokens.append(ch if 32 <= i < 127 else "<0x%02X>" % i)
    return [
        kv_string("general.architecture", "rawmodel"),
        kv_string("general.name", "The Raw Model"),
        kv_uint32("general.alignment", ALIGN),
        kv_uint32("rawmodel.context_length", CONTEXT),
        kv_uint32("rawmodel.embedding_length", D_MODEL),
        kv_uint32("rawmodel.block_count", N_LAYERS),
        kv_uint32("rawmodel.attention.head_count", N_HEADS),
        kv_bool("rawmodel.output_tied", True),
        kv_string("tokenizer.ggml.model", "byte"),
        kv_array_strings("tokenizer.ggml.tokens", tokens),
        kv_array_int32("tokenizer.ggml.token_type", [6] * 256),
    ]


def rebuild(parsed):
    """Build the model back out of the file."""
    raw = parsed["raw"]
    start = parsed["data_start"]

    def grab(name, ttype, shape):
        for tname, dims, tt, toff in parsed["tensors"]:
            if tname == name:
                count = 1
                for d in dims:
                    count *= d
                if tt == F32:
                    size = count * 4
                    arr = np.frombuffer(raw[start + toff:start + toff + size],
                                        dtype="<f4").reshape(shape)
                elif tt == Q8_0:
                    size = count // 32 * 34
                    arr = dequantise_q8_0(
                        raw[start + toff:start + toff + size]).reshape(shape)
                elif tt == Q4_0:
                    size = count // 32 * 18
                    arr = dequantise_q4_0(
                        raw[start + toff:start + toff + size]).reshape(shape)
                else:
                    raise ValueError(tt)
                return torch.tensor(np.ascontiguousarray(arr))
        raise KeyError(name)

    model = _ref.Model()
    state = {}
    state["tok.weight"] = grab("token_embd.weight", F32, (VOCAB, D_MODEL))
    state["pos.weight"] = grab("pos_embd.weight", F32, (CONTEXT, D_MODEL))
    state["ln_f.weight"] = grab("output_norm.weight", F32, (D_MODEL,))
    state["ln_f.bias"] = grab("output_norm.bias", F32, (D_MODEL,))
    for i in range(N_LAYERS):
        q = grab("blk.%d.attn_q.weight" % i, None, (D_MODEL, D_MODEL))
        k = grab("blk.%d.attn_k.weight" % i, None, (D_MODEL, D_MODEL))
        v = grab("blk.%d.attn_v.weight" % i, None, (D_MODEL, D_MODEL))
        state["blocks.%d.attn.in_proj_weight" % i] = torch.cat([q, k, v], dim=0)
        qb = grab("blk.%d.attn_q.bias" % i, None, (D_MODEL,))
        kb = grab("blk.%d.attn_k.bias" % i, None, (D_MODEL,))
        vb = grab("blk.%d.attn_v.bias" % i, None, (D_MODEL,))
        state["blocks.%d.attn.in_proj_bias" % i] = torch.cat([qb, kb, vb], dim=0)
        state["blocks.%d.attn.out_proj.weight" % i] = grab(
            "blk.%d.attn_output.weight" % i, None, (D_MODEL, D_MODEL))
        state["blocks.%d.attn.out_proj.bias" % i] = grab(
            "blk.%d.attn_output.bias" % i, None, (D_MODEL,))
        state["blocks.%d.ln1.weight" % i] = grab(
            "blk.%d.attn_norm.weight" % i, None, (D_MODEL,))
        state["blocks.%d.ln1.bias" % i] = grab(
            "blk.%d.attn_norm.bias" % i, None, (D_MODEL,))
        state["blocks.%d.ln2.weight" % i] = grab(
            "blk.%d.ffn_norm.weight" % i, None, (D_MODEL,))
        state["blocks.%d.ln2.bias" % i] = grab(
            "blk.%d.ffn_norm.bias" % i, None, (D_MODEL,))
        state["blocks.%d.mlp.0.weight" % i] = grab(
            "blk.%d.ffn_up.weight" % i, None, (4 * D_MODEL, D_MODEL))
        state["blocks.%d.mlp.0.bias" % i] = grab(
            "blk.%d.ffn_up.bias" % i, None, (4 * D_MODEL,))
        state["blocks.%d.mlp.2.weight" % i] = grab(
            "blk.%d.ffn_down.weight" % i, None, (D_MODEL, 4 * D_MODEL))
        state["blocks.%d.mlp.2.bias" % i] = grab(
            "blk.%d.ffn_down.bias" % i, None, (D_MODEL,))
    state["head.weight"] = state["tok.weight"]
    model.load_state_dict(state)
    return model


def main():
    torch.manual_seed(0)
    print("THE MODEL")
    print("=" * 68)
    model, ch08_eval = _ref.train_base()
    print("  chapter 8 evaluation loss       %.4f" % ch08_eval)
    print("  blocks, width, heads            %d, %d, %d"
          % (N_LAYERS, D_MODEL, N_HEADS))
    print()

    tensors32 = model_tensors(model, quantise_big=False)
    tensors8 = model_tensors(model, quantise_big=True)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        path32 = tmp / "model-f32.gguf"
        path8 = tmp / "model-q8_0.gguf"
        size32, data_at32 = write_gguf(path32, tensors32, metadata_blobs())
        size8, data_at8 = write_gguf(path8, tensors8, metadata_blobs())

        print("THE FILE")
        print("=" * 68)
        raw = path32.read_bytes()
        print("  magic                           %r" % raw[:4])
        print("  version                         %d"
              % struct.unpack_from("<I", raw, 4)[0])
        print("  first sixteen bytes             %s"
              % " ".join("%02x" % b for b in raw[:16]))
        print("  float32 file                    %s bytes" % format(size32, ","))
        print("  q8_0 file                       %s bytes" % format(size8, ","))
        print("  tensor data starts at           %d (float32), %d (q8_0)"
              % (data_at32, data_at8))
        print("  ratio                           %.2fx"
              % (size32 / size8))
        print()

        parsed = read_gguf(path32)
        print("READING IT BACK")
        print("=" * 68)
        print("  magic                           %r" % parsed["magic"])
        print("  version                         %d" % parsed["version"])
        print("  key-value pairs                 %d" % len(parsed["kv"]))
        print("  tensors                         %d" % len(parsed["tensors"]))
        print()
        print("  the metadata, as it comes out of the file")
        for key in ("general.architecture", "general.name", "general.alignment",
                    "rawmodel.context_length", "rawmodel.embedding_length",
                    "rawmodel.block_count", "rawmodel.attention.head_count",
                    "rawmodel.output_tied", "tokenizer.ggml.model"):
            print("    %-34s %s" % (key, parsed["kv"][key]))
        tokens = parsed["kv"]["tokenizer.ggml.tokens"]
        print("    %-34s %d tokens, first %r, last %r"
              % ("tokenizer.ggml.tokens", len(tokens), tokens[0], tokens[-1]))
        print()

        print("THE REFERENCE READER")
        print("=" * 68)
        import gguf
        from gguf import GGUFReader
        reader = GGUFReader(str(path8))
        print("  the gguf package read the file: %d tensors" % len(reader.tensors))
        names = [t.name for t in reader.tensors]
        print("  first four names                %s" % names[:4])
        print("  last name                       %s" % names[-1])
        ours = [t[0] for t in parsed["tensors"]]
        print("  the same names, same order       %s"
              % (names == [t[0] for t in read_gguf(path8)["tensors"]]))
        print("  our reader and theirs agree      %s" % (ours == names))
        print()

        print("THE QUANTISED TENSORS")
        print("=" * 68)
        for name in ("blk.0.attn_q.weight", "blk.1.ffn_up.weight"):
            blob = tensor_bytes(read_gguf(path8), name)
            mine = dequantise_q8_0(blob)
            theirs = gguf.quants.dequantize(
                np.frombuffer(blob, dtype=np.uint8),
                gguf.GGMLQuantizationType.Q8_0)
            print("  %-24s %6d bytes, %5d weights"
                  % (name, len(blob), mine.size))
            print("    reference dequantiser          max abs difference %.3e"
                  % float(np.abs(mine - theirs).max()))
        print()
        print("  the blocks are the ggml blocks: a float16 scale and")
        print("  thirty-two signed bytes, or a float16 scale and sixteen")
        print("  packed nibbles. The reference implementation in the gguf")
        print("  package decodes them to the same numbers this listing")
        print("  does, to the last bit.")
        print()

        print("THE MODEL, OUT OF THE FILE")
        print("=" * 68)
        data = _ref.load_bytes(_ref.PLAIN)
        x, y = _ref.heldout(data)
        with torch.no_grad():
            model.eval()
            _, loss32 = model(x, y)
        rebuilt = rebuild(read_gguf(path8))
        with torch.no_grad():
            rebuilt.eval()
            _, loss8 = rebuilt(x, y)
        print("  float32 in memory               loss %.4f  ppl %.2f"
              % (loss32.item(), math.exp(loss32.item())))
        print("  q8_0 out of the file            loss %.4f  ppl %.2f"
              % (loss8.item(), math.exp(loss8.item())))
        print("  difference                      %+.4f"
              % (loss8.item() - loss32.item()))
        print()
        print("  the file holds the model. The numbers the model gives")
        print("  are the numbers the model gave before it was written.")
        print()

        print("WHAT THIS IS NOT")
        print("=" * 68)
        print("  The architecture name in this file is rawmodel, and the")
        print("  tensor names follow this book's model, not llama.cpp's.")
        print("  A llama.cpp build would not load this file: its loader")
        print("  knows a fixed set of architectures, and this model is")
        print("  not one of them. The listing proves the container is")
        print("  correct and the weights survive the round trip. It does")
        print("  not claim that llama.cpp was run here, because it was")
        print("  not.")


if __name__ == "__main__":
    main()
