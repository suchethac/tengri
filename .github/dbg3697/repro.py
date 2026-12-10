import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
x = jnp.asarray(np.linspace(1e-3, 3.0, 100001))
y = jnp.asarray(np.linspace(-0.999, 0.999, 100001))
for name, v in {
    "log": jnp.log(x),
    "log1p": jnp.log1p(y),
    "erfinv": jax.scipy.special.erfinv(y),
    "normal": jax.random.normal(jax.random.PRNGKey(0), (100001,)),
    "normal32": jax.random.normal(jax.random.PRNGKey(0), (100001,), jnp.float32),
    "erfinv_ref_input": y,
}.items():
    v = np.asarray(v)
    print(jax.__version__, name, v.dtype, v.view(np.uint32).sum(dtype=np.uint64))
print(jax.__version__, "erfinv(0.5)", float(jax.scipy.special.erfinv(jnp.asarray(0.5))).hex())
print(jax.__version__, "first normals", [float(t).hex() for t in jax.random.normal(jax.random.PRNGKey(0), (3,))])
print(jax.make_jaxpr(jax.scipy.special.erfinv)(0.5))
