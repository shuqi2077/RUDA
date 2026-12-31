"""Opt-in Transformers AttentionInterface registration for RUDA block attention."""
from __future__ import annotations

import torch
from .attention import scaled_dot_product_attention
from .block_attention import block_scaled_dot_product_attention


def register_transformers_attention(name='ruda_block',*,query_block_size=128,key_block_size=256,
                                    implementation='block'):
    """Register attention AND the standard HF padding/causal-mask adapter.

    Select the returned name through Transformers' attn_implementation option.
    No model is patched and no built-in implementation is overridden. Models
    must use AttentionInterface. HF's standard mask construction may itself
    allocate a dense mask; score/probability storage remains block-bounded.
    """
    from transformers.modeling_utils import AttentionInterface,ALL_ATTENTION_FUNCTIONS
    from transformers.masking_utils import AttentionMaskInterface,ALL_MASK_ATTENTION_FUNCTIONS
    if implementation not in ('block', 'native'):
        raise ValueError('attention implementation must be block or native')
    if not isinstance(name,str) or not name.startswith('ruda_'):
        raise ValueError('use a distinct ruda_ attention registration name')
    if any(type(n) is not int or n<=0 for n in (query_block_size,key_block_size)):
        raise ValueError('attention tile sizes must be positive integers')
    if name in ALL_ATTENTION_FUNCTIONS or name in ALL_MASK_ATTENTION_FUNCTIONS:
        raise ValueError('attention registration name already exists')

    def attention(module,query,key,value,attention_mask,dropout=0.,scaling=None,is_causal=None,**kwargs):
        if query.ndim!=4 or key.ndim!=4 or value.ndim!=4:
            raise ValueError('Transformers attention requires [batch,heads,tokens,features] tensors')
        if kwargs.get('output_attentions',False) or kwargs.get('head_mask') is not None:
            raise ValueError('block attention does not return quadratic weights or implement head masking')
        if attention_mask is not None:
            if attention_mask.ndim!=4:
                raise ValueError('HF must construct a 4-D boolean/additive attention mask')
            attention_mask=attention_mask[...,:key.shape[-2]]
            if is_causal:
                raise ValueError('do not add causal masking to an already prepared HF mask')
            causal=False
        elif is_causal is not None:
            if type(is_causal) is not bool:raise ValueError('is_causal must be explicit boolean metadata')
            causal=is_causal
        elif hasattr(module,'is_causal'):
            causal=bool(module.is_causal) and query.shape[-2]>1
        else:
            raise ValueError('supply is_causal or a module-declared causal policy when no mask exists')
        window=None
        requested_window=kwargs.get('sliding_window')
        if requested_window is not None and attention_mask is None:
            if type(requested_window) is not int or requested_window<=0 or not causal:
                raise ValueError('unmasked sliding attention requires a positive causal window')
            window=(requested_window-1,0)
        from ._parallel_rng import module_partition
        partition=module_partition(module,query.shape[1]) if query.device.type=='ruda' else {}
        if (implementation == 'native' and kwargs.get('softcap') is None
                and (not causal or query.shape[-2] == key.shape[-2])
                and (window is None or query.device.type == 'ruda')):
            if query.device.type == 'ruda':
                precision = ('flash' if window is None and query.dtype == torch.bfloat16 and dropout == 0
                    and (scaling is None or scaling > 0)
                    and attention_mask is None and query.shape[-2:] == (512,128)
                    and key.shape[-2:] == (512,128) and value.shape[-2:] == (512,128) else 'fp32')
                output = scaled_dot_product_attention(query, key, value, attn_mask=attention_mask,
                    dropout_p=dropout, is_causal=causal, scale=scaling,
                    enable_gqa=query.shape[1] != key.shape[1], precision=precision,
                    window_size=requested_window if window is not None else None, **partition)
            else:
                from torch.nn.functional import scaled_dot_product_attention as torch_attention
                output = torch_attention(query, key, value, attn_mask=attention_mask,
                    dropout_p=dropout, is_causal=causal, scale=scaling,
                    enable_gqa=query.shape[1] != key.shape[1])
            return output.transpose(1, 2).contiguous(), None
        offset=key.shape[-2]-query.shape[-2]
        if (query.device.type=='ruda' and query.dtype in (torch.float16,torch.bfloat16,torch.float32)
                and not torch.is_grad_enabled() and dropout==0
                and kwargs.get('softcap') is None and (not causal or offset==0)
                and query.shape[-2]>0 and key.shape[-2]>0):
            output=scaled_dot_product_attention(query,key,value,attn_mask=attention_mask,
                is_causal=causal,scale=scaling,enable_gqa=query.shape[1]!=key.shape[1],
                window_size=requested_window if window is not None else None,**partition)
        else:
            output=block_scaled_dot_product_attention(query,key,value,attn_mask=attention_mask,
                dropout_p=dropout,is_causal=causal,scale=scaling,enable_gqa=query.shape[1]!=key.shape[1],
                query_block_size=query_block_size,key_block_size=key_block_size,
                causal_offset=offset,window_size=window,softcap=kwargs.get('softcap'),**partition)
        return output.transpose(1,2).contiguous(),None

    # An unregistered mask backend would make HF discard padding/packed masks.
    # Keep its standard sdpa mask policy for padded/cached/packed inputs, while
    # eliding 4D vmap mask materialization on unpadded RUDA causal/sliding prefill.
    base_mask=ALL_MASK_ATTENTION_FUNCTIONS['sdpa']

    def ruda_mask(*args, **kwargs):
        cache_pos = kwargs.get('cache_position')
        kv_len = kwargs.get('kv_length')
        kv_off = kwargs.get('kv_offset', 0)
        attn_m = kwargs.get('attention_mask')
        if (isinstance(cache_pos, torch.Tensor)
                and cache_pos.device.type == 'ruda'
                and not torch.is_grad_enabled()
                and kv_off == 0
                and isinstance(kv_len, int)
                and cache_pos.ndim == 1
                and cache_pos.shape[0] == kv_len
                and kwargs.get('and_mask_function') is None
                and kwargs.get('or_mask_function') is None):
            if attn_m is None:
                return None
            if (isinstance(attn_m, torch.Tensor)
                    and attn_m.ndim == 2
                    and attn_m.shape[1] >= kv_len
                    and bool(attn_m[:, :kv_len].all())):
                return None
        return base_mask(*args, **kwargs)

    AttentionMaskInterface.register(name,ruda_mask)
    AttentionInterface.register(name,attention)
    return name
