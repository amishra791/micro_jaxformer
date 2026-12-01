from micro_jaxformer.parallelism.sharding import ShardingRules

import jax
import jax.numpy as jnp

from flax import nnx

import math

def compute_expert_capacity(seq_len: int, top_k: int, n_experts: int, capacity_factor: float) -> int:
    return max(1, math.ceil(capacity_factor * seq_len * top_k / n_experts))


def build_padded_dispatch_tensors(top_k_indices, top_k_weights, *, n_experts, capacity, dtype):
    b, s, k = top_k_indices.shape
    e = n_experts
    c = capacity

    one_hot_k = jax.nn.one_hot(top_k_indices, e, dtype=jnp.int32) # (B, S, k, E)
    expert_mask = one_hot_k.sum(axis=2) # (B, S, E)
    router_weights = (one_hot_k.astype(jnp.float32) * top_k_weights[..., None]).sum(axis=2) # (B, S, E)
    slot_idx = jnp.cumsum(expert_mask, axis=1) - 1
    in_capacity = expert_mask * (slot_idx < c).astype(jnp.int32) # (B, S, E)
    dispatch_mask = jax.nn.one_hot(slot_idx, c, dtype=dtype) * in_capacity[..., None].astype(dtype) # (B, S, E, C)
    combine_weights = dispatch_mask * router_weights[..., None]

    expert_counts = expert_mask.sum(axis=(0, 1)).astype(jnp.float32)
    dropped_frac = 1.0 - in_capacity.sum().astype(jnp.float32) / jnp.float32(b * s * k)

    return dispatch_mask, combine_weights, expert_counts, dropped_frac

def padded_token_choice_ffn(
        x, top_k_indices, top_k_weights, 
        *, 
        w_up, w_down, w_gate=None,
        mlp_activation="swiglu", n_experts, capacity_factor,
        sharding_rules: ShardingRules
    ): 
    b, s, d = x.shape
    _, _, k = top_k_indices.shape

    capacity = compute_expert_capacity(seq_len=s, top_k=k, n_experts=n_experts, capacity_factor=capacity_factor)
    dispatch_mask, combine_weights, expert_counts, dropped_frac = build_padded_dispatch_tensors(
        top_k_indices, top_k_weights, n_experts=n_experts, capacity=capacity, dtype=x.dtype
    )

    w_up = w_up.astype(x.dtype)
    w_down = w_down.astype(x.dtype)
    if w_gate is not None:
        w_gate = w_gate.astype(x.dtype)

    expert_in = jnp.einsum("bsd,bsec->becd", x, dispatch_mask)
    expert_in = sharding_rules.constrain(expert_in, ("data", "experts", None, None))

    if mlp_activation == "swiglu":
        gate = jnp.einsum("becd,edf->becf", expert_in, w_gate)
        up = jnp.einsum("becd,edf->becf", expert_in, w_up)
        hidden = nnx.silu(gate) * up
    else:
        up = jnp.einsum("becd,edf->becf", expert_in, w_up)
        hidden = jnp.square(nnx.relu(up))

    hidden = sharding_rules.constrain(hidden, ("data", "experts", None, "mlp"))
    expert_out = jnp.einsum("becf,efd->becd", hidden, w_down)

    out = jnp.einsum("becd,bsec->bsd", expert_out, combine_weights)
    out = sharding_rules.constrain(out, ("batch", None, None))
    return out, expert_counts, dropped_frac


def _ragged_ffn(
        x_gmm, w_up, w_down, w_gate, 
        group_sizes,
        *,
        mlp_activation="swiglu"
):
    if mlp_activation == "swiglu":
        assert w_gate is not None
        gate = jax.lax.ragged_dot(x_gmm, w_gate, group_sizes=group_sizes, preferred_element_type=x_gmm.dtype)
        up = jax.lax.ragged_dot(x_gmm, w_up, group_sizes=group_sizes, preferred_element_type=x_gmm.dtype)
        hidden = nnx.silu(gate) * up
    else:
        up = jax.lax.ragged_dot(x_gmm, w_up, group_sizes=group_sizes, preferred_element_type=x_gmm.dtype)
        hidden = jnp.square(nnx.relu(up))

    out = jax.lax.ragged_dot(hidden, w_down, group_sizes=group_sizes, preferred_element_type=x_gmm.dtype)
    return out


def compute_a2a_params(
    traffic_matrix: jax.Array,
    rank: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  """Maps a (P, P) int32 [src, dst] count matrix to ragged_all_to_all args."""
  traffic = traffic_matrix.astype(jnp.int32)
  send_sizes = traffic[rank]
  recv_sizes = traffic[:, rank]
  input_offsets = (jnp.cumsum(traffic, axis=1, dtype=jnp.int32) - traffic)[rank]
  output_offsets = (jnp.cumsum(traffic, axis=0, dtype=jnp.int32) - traffic)[rank]
  return input_offsets, send_sizes, output_offsets, recv_sizes


def _ragged_all_to_all(
    operand: jax.Array,
    output: jax.Array,
    input_offsets: jax.Array,
    send_sizes: jax.Array,
    output_offsets: jax.Array,
    recv_sizes: jax.Array,
    *,
    axis_name: str,
    use_native: bool,
) -> jax.Array:
  """Native jax.lax.ragged_all_to_all on TPU/GPU + differentiable CPU fallback."""
  if use_native:
    return jax.lax.ragged_all_to_all(
        operand,
        output,
        input_offsets,
        send_sizes,
        output_offsets,
        recv_sizes,
        axis_name=axis_name,
    )

  n_in = operand.shape[0]
  m_out = output.shape[0]
  if n_in == 0 or m_out == 0:
    return output

  all_op = jax.lax.all_gather(operand, axis_name=axis_name, axis=0, tiled=False)
  in_off = jax.lax.all_to_all(
      input_offsets, axis_name=axis_name, split_axis=0, concat_axis=0, tiled=True
  )
  out_off = jax.lax.all_to_all(
      output_offsets, axis_name=axis_name, split_axis=0, concat_axis=0, tiled=True
  )
  row = jnp.arange(m_out, dtype=jnp.int32)[:, None]
  in_slice = (row >= out_off[None, :]) & (row < (out_off + recv_sizes)[None, :])
  covered = jnp.any(in_slice, axis=1)
  src = jnp.argmax(in_slice, axis=1)
  src_row = jnp.clip(in_off[src] + (row[:, 0] - out_off[src]), 0, n_in - 1)
  covered_nd = covered.reshape((m_out,) + (1,) * (operand.ndim - 1))
  return jnp.where(covered_nd, all_op[src, src_row], output)


def dropless_token_choice_ffn(
    x,
    top_k_indices,
    top_k_weights,
    *,
    w_up,
    w_down,
    w_gate=None,
    mlp_activation="swiglu",
    n_experts,
    sharding_rules: ShardingRules,
    use_native_ragged_a2a: bool | None = None,
):
  mesh = sharding_rules.mesh
  fsdp_size = sharding_rules.axis_size("fsdp")
  ep_size = sharding_rules.axis_size("ep")
  tp_size = sharding_rules.axis_size("tp")

  if ep_size > 1 and n_experts % ep_size != 0:
    raise ValueError(
        f"n_experts ({n_experts}) must be divisible by ep_size ({ep_size})."
    )

  if mesh is not None:
    x_pspec = sharding_rules.resolve_pspec(("batch", None, None), x.shape, strict=False)
    b_spec = x_pspec[0]
    batch_axes = (b_spec,) if isinstance(b_spec, str) else (b_spec or ())
    ep_sharded_batch = (ep_size > 1) and ("ep" in batch_axes)
  else:
    x_pspec = None
    ep_sharded_batch = False

  use_native = (
      use_native_ragged_a2a
      if use_native_ragged_a2a is not None
      else (mesh is not None and mesh.devices.flat[0].platform != "cpu")
  )

  # Global counts across all (Z, X, P) chips -> replicated [E]
  expert_counts = jnp.bincount(
      top_k_indices.reshape(-1), length=n_experts
  ).astype(jnp.float32)
  dropped_frac = jnp.asarray(0.0, dtype=jnp.float32)

  # Cast before shard_map so ragged_dot gets matching dtypes & AllGather_X moves bf16
  w_up = w_up.astype(x.dtype)
  w_down = w_down.astype(x.dtype)
  if w_gate is not None:
    w_gate = w_gate.astype(x.dtype)

  def _local_fn(x_loc, idx_loc, weights_loc, w_up_loc, w_down_loc, w_gate_loc):
    if fsdp_size > 1:
       w_up_loc = jax.lax.all_gather(w_up_loc, "fsdp", axis=1, tiled=True)
       w_down_loc = jax.lax.all_gather(w_down_loc, "fsdp", axis=2, tiled=True)
       if w_gate_loc is not None:
          w_gate_loc = jax.lax.all_gather(w_gate_loc, "fsdp", axis=1, tiled=True)
    
    b_loc, s, d = x_loc.shape
    k = idx_loc.shape[-1]
    n_loc = b_loc * s
    m_loc = n_loc * k

    idx_flat = idx_loc.reshape(m_loc)
    x_flat = x_loc.reshape(n_loc, d)

    if ep_size == 1:
      # --- REGIME 1: P = 1 ---
      group_sizes = jnp.bincount(idx_flat, length=n_experts).astype(jnp.int32)
      sort_order = jnp.argsort(idx_flat)
      x_sorted = x_flat[sort_order // k]                # [M_{Z,X}, D]

      ffn_out = _ragged_ffn(
          x_sorted,
          w_up_loc,
          w_down_loc,
          w_gate_loc,
          group_sizes,
          mlp_activation=mlp_activation,
      )                                                 # [M_{Z,X}, D]{U_Y}

      ffn_out_orig = ffn_out[jnp.argsort(sort_order)].reshape(b_loc, s, k, d)
      out_loc = jnp.sum(
          weights_loc[..., None].astype(x_loc.dtype) * ffn_out_orig,
          axis=2,
      )                                                 # [B_{Z,X}, S, D]{U_Y}
      if tp_size > 1:
        out_loc = jax.lax.psum(out_loc, "tp")           # [B_{Z,X}, S, D]
      return out_loc

    e_loc = n_experts // ep_size
    ep_rank = jax.lax.axis_index("ep")

    if not ep_sharded_batch:
      # --- REGIME 3: P > 1, replicated batch [B_{Z,X}, S, D] (or B = 1) ---
      local_id = idx_flat - ep_rank * e_loc
      is_local = (local_id >= 0) & (local_id < e_loc)
      masked_id = jnp.where(is_local, local_id, e_loc)  # remote -> sentinel e_loc

      sort_order = jnp.argsort(masked_id)
      group_sizes = jnp.bincount(masked_id, length=e_loc + 1)[:e_loc].astype(jnp.int32)
      x_sorted = x_flat[sort_order // k]                # [M_{Z,X}, D]

      ffn_out = _ragged_ffn(
          x_sorted,
          w_up_loc,
          w_down_loc,
          w_gate_loc,
          group_sizes,
          mlp_activation=mlp_activation,
      )                                                 # [M_{Z,X}, D]{U_Y}

      ffn_out_orig = ffn_out[jnp.argsort(sort_order)]
      ffn_out_orig = jnp.where(
          is_local[:, None], ffn_out_orig, jnp.zeros((), dtype=ffn_out.dtype)
      ).reshape(b_loc, s, k, d)
      out_loc = jnp.sum(
          weights_loc[..., None].astype(x_loc.dtype) * ffn_out_orig,
          axis=2,
      )                                                 # [B_{Z,X}, S, D]{U_{P,Y}}
      reduce_axes = ("ep", "tp") if tp_size > 1 else "ep"
      return jax.lax.psum(out_loc, reduce_axes)         # [B_{Z,X}, S, D]

    # --- REGIME 2: P > 1, folded batch [B_{Z,X,P}, S, D] ---
    # 1. Sort #1 by global expert -> P contiguous dst-rank blocks
    sort_order = jnp.argsort(idx_flat)
    x_sorted = x_flat[sort_order // k]                  # [M_{Z,X,P}, D]

    local_counts = jnp.bincount(idx_flat, length=n_experts).astype(jnp.int32)
    all_counts = jax.lax.all_gather(
        local_counts, axis_name="ep", axis=0, tiled=False
    )                                                   # [P_src, E]
    counts_3d = all_counts.reshape(ep_size, ep_size, e_loc)
    send_matrix = jnp.sum(counts_3d, axis=2, dtype=jnp.int32)  # [P_src, P_dst]

    # 2. Forward dispatch RaggedAllToAll_P (P jumps from M -> dst owner)
    m_recv = ep_size * n_loc * min(k, e_loc)
    in_off, send_sz, out_off, recv_sz = compute_a2a_params(send_matrix, ep_rank)
    x_recv = _ragged_all_to_all(
        x_sorted,
        jnp.zeros((m_recv, d), dtype=x_sorted.dtype),
        in_off,
        send_sz,
        out_off,
        recv_sz,
        axis_name="ep",
        use_native=use_native,
    )                                                   # [M^recv_{Z,X,dst=P}, D]

    # 3. Sort #2: regroup (src, e_loc) -> e_loc, pinning trailing pad with sentinel e_loc
    recv_counts = counts_3d[:, ep_rank, :]              # (P, e_loc)
    flat_counts = recv_counts.reshape(-1)               # (P * e_loc,)
    pad_count = (m_recv - jnp.sum(flat_counts, dtype=jnp.int32))[None]
    ids = jnp.concatenate([
        jnp.tile(jnp.arange(e_loc, dtype=jnp.int32), ep_size),
        jnp.array([e_loc], dtype=jnp.int32),
    ])
    cnts = jnp.concatenate([flat_counts, pad_count])
    row_expert_ids = jnp.repeat(ids, cnts, total_repeat_length=m_recv)
    local_sort = jnp.argsort(row_expert_ids)
    x_gmm = x_recv[local_sort]                          # [M^recv_{Z,X,dst=P}, D]
    local_group_sizes = jnp.sum(recv_counts, axis=0, dtype=jnp.int32)  # [E_P]

    # 4. Local grouped GEMM + undo Sort #2
    y_gmm = _ragged_ffn(
        x_gmm,
        w_up_loc,
        w_down_loc,
        w_gate_loc,
        local_group_sizes,
        mlp_activation=mlp_activation,
    )                                                   # [M^recv_{Z,X,dst=P}, D]{U_Y}
    y_recv = y_gmm[jnp.argsort(local_sort)]

    # 5. Reverse combine RaggedAllToAll_P via send_matrix.T (P jumps back to home M)
    rev_in_off, rev_send_sz, rev_out_off, rev_recv_sz = compute_a2a_params(
        send_matrix.T, ep_rank
    )
    y_back = _ragged_all_to_all(
        y_recv,
        jnp.zeros((m_loc, d), dtype=y_recv.dtype),
        rev_in_off,
        rev_send_sz,
        rev_out_off,
        rev_recv_sz,
        axis_name="ep",
        use_native=use_native,
    )                                                   # [M_{Z,X,P}, D]{U_Y}

    # 6. Undo Sort #1 + weighted sum over K + deferred AllReduce_Y (tp)
    ffn_out_orig = y_back[jnp.argsort(sort_order)].reshape(b_loc, s, k, d)
    out_loc = jnp.sum(
        weights_loc[..., None].astype(x_loc.dtype) * ffn_out_orig,
        axis=2,
    )                                                   # [B_{Z,X,P}, S, D]{U_Y}
    if tp_size > 1:
      out_loc = jax.lax.psum(out_loc, "tp")             # [B_{Z,X,P}, S, D]
    return out_loc

  if mesh is None:
    out = _local_fn(x, top_k_indices, top_k_weights, w_up, w_down, w_gate)
  else:
    w_up_spec = sharding_rules.resolve_pspec(("experts", "embed", "mlp"), w_up.shape, strict=True)
    w_down_spec = sharding_rules.resolve_pspec(("experts", "mlp", "embed"), w_down.shape, strict=True)
    w_gate_spec = (
        sharding_rules.resolve_pspec(("experts", "embed", "mlp"), w_gate.shape, strict=True)
        if w_gate is not None
        else None
    )
    in_specs = (x_pspec, x_pspec, x_pspec, w_up_spec, w_down_spec, w_gate_spec)
    out = jax.shard_map(
        _local_fn,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=x_pspec,
        check_vma=False,
    )(x, top_k_indices, top_k_weights, w_up, w_down, w_gate)

  return out, expert_counts, dropped_frac

    