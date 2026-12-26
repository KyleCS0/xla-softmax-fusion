"""Shows whether XLA computes an attention softmax in one GPU kernel or two.

  python repro.py            compile one attention layer with the installed JAX (needs a GPU, no weights)
  python repro.py out.hlo    read optimized HLO, e.g. from hlo-opt (needs neither JAX nor a GPU)
"""
import re
import sys


def compile_attention():
    import jax
    import jax.numpy as jnp

    assert jax.default_backend() == "gpu", "JAX is not using a GPU"
    print("jax", jax.__version__, jax.devices()[0].device_kind)
    K, G, H, T = 2, 4, 64, 1024  # key/value heads, query heads per group, head size, tokens

    def attn(q, k, v, m):  # reduced example with the grouped einsums of Google's gemma library
        b, t, n, h = q.shape
        logits = jnp.einsum("BTKGH,BSKH->BTKGS", q.reshape(b, t, K, G, h), k)
        logits = jnp.where(m[:, :, None, :], logits.reshape(b, t, n, T), jnp.finfo(q.dtype).min)
        probs = jax.nn.softmax(logits, axis=-1).astype(k.dtype).reshape(b, t, K, G, T)
        return jnp.einsum("BTKGS,BSKH->BTKGH", probs, v).reshape(b, t, n, h)

    def arg(*shape, dtype=jnp.bfloat16):
        return jax.ShapeDtypeStruct(shape, dtype)

    args = arg(1, T, K * G, H), arg(1, T, K, H), arg(1, T, K, H), arg(1, T, T, dtype=jnp.bool_)
    return jax.jit(attn).lower(*args).compile().as_text()


def reductions(hlo):
    """Maps 'maximum' and 'add' to the computations that reduce with them."""
    bodies = re.findall(r"^(?:ENTRY )?%?([\w.\-]+) \(.*?\{\n(.*?)^\}", hlo, re.M | re.S)
    reducer = {}
    for name, body in bodies:
        root = re.search(r"ROOT .* (maximum|add)\(", body)
        if root:
            reducer[name] = root.group(1)
    found = {"maximum": [], "add": []}
    for name, body in bodies:
        for target in re.findall(r" reduce\(.*to_apply=%?([\w.\-]+)", body):
            if target in reducer:
                found[reducer[target]].append(name)
    return found


if __name__ == "__main__":
    found = reductions(open(sys.argv[1]).read() if len(sys.argv) > 1 else compile_attention())
    if not found["maximum"] or not found["add"]:
        sys.exit("No max or sum reduction found. Is this the optimized HLO of a softmax?")
    print("max reduction in:", ", ".join(found["maximum"]) or "-")
    print("sum reduction in:", ", ".join(found["add"]) or "-")
    print("one kernel" if found["maximum"] and set(found["maximum"]) == set(found["add"]) else "separate kernels")
