"""Student implementation of the final project's image encoder.

Complete TODO-01 through TODO-06 using NumPy. Model parameters are supplied.
The public classes retain the final project's interface. helpers.py is provided.

Forward pipeline (OpenCLIP ViT-B-32, image tower):
    [B,3,224,224]  --patchify-->  [B,49,3072]
                   --embed-->     [B,50,768]  (CLS + 49 patches + positions)
                   --pre_norm-->  [B,50,768]
                   --12 blocks--> [B,50,768]
                   --CLS/post_norm/proj/unit_vector--> [B,512]

All stored linear weights use the [out, in] layout, except visual.proj which is
already [in, out] = [768, 512]. Every array stays float32 throughout.
"""
import numpy as np
from helpers import LayerNorm, GELU, attention_weights, causal_mask, unit_vector


class MultiHeadAttention:
    def __init__(self, weights, prefix, heads):
        self.qkv_weight = weights[prefix + '.in_proj_weight']  # [3D,D]
        self.qkv_bias = weights[prefix + '.in_proj_bias']      # [3D]
        self.out_weight = weights[prefix + '.out_proj.weight']  # [D,D]
        self.out_bias = weights[prefix + '.out_proj.bias']
        self.heads = heads
        self.width = self.out_bias.shape[0]
        self.head_dim = self.width // heads

    def split_heads(self, x):
        """TODO-02. Input [B,N,D], return [B,H,N,D/H].

        In this image model D=768, H=12 and D/H=64. Use reshape/transpose.
        Research the head organization independently. Preserve token order.

        The last axis is split into (H, D/H) blocks: contiguous groups of 64
        features belong to the same head. Inserting the head axis *before* the
        token axis via transpose(0, 2, 1, 3) gives [B,H,N,D/H] without mixing
        token order or feature slices.
        """
        B, N, D = x.shape
        H, d = self.heads, self.head_dim
        assert D == H * d, 'feature width must equal heads * head_dim'
        # [B,N,D] -> [B,N,H,d] (split the feature axis into H heads)
        x_heads = x.reshape(B, N, H, d)
        # [B,N,H,d] -> [B,H,N,d] (group by head, keep tokens in order)
        return x_heads.transpose(0, 2, 1, 3)

    def __call__(self, x, causal=False):
        # Given: stored linear weights use [out,in]. Parameters stay fixed.
        # qkv: [B,N,3D]; one shared projection produces Q, K and V together.
        qkv = x @ self.qkv_weight.T + self.qkv_bias
        q = self.split_heads(qkv[:, :, :self.width])
        k = self.split_heads(qkv[:, :, self.width:2*self.width])
        v = self.split_heads(qkv[:, :, 2*self.width:])

        # TODO-03a: query/key comparisons, scaled by sqrt(head_dim).
        # q,k,v: [B,H,N,64]. scores must have [B,H,N,N].
        # swapaxes(-1,-2) transposes ONLY the final two axes of the 4-D k,
        # so the batch and head groups stay aligned: [B,H,d,N].
        scale = np.sqrt(np.float32(self.head_dim))
        scores = (q @ np.swapaxes(k, -1, -2)) / scale  # [B,H,N,N]

        # Given for later text-encoder compatibility. Images use causal=False.
        if causal:
            scores = causal_mask(scores)
        coefficients = attention_weights(scores)  # supplied numerical helper

        # TODO-03b: mix value rows using coefficients; then join head outputs.
        # context: [B,H,N,64], merged: [B,N,D].
        # Each query row gets a convex combination of all value rows.
        context = coefficients @ v  # [B,H,N,64]
        # Undo split_heads: [B,H,N,d] -> [B,N,H,d] -> [B,N,D].
        merged = context.transpose(0, 2, 1, 3).reshape(x.shape[0], x.shape[1], self.width)

        # TODO-03c: output projection, using out_weight and out_bias.
        # Return [B,N,D]. Remember the stored linear-weight orientation.
        return merged @ self.out_weight.T + self.out_bias


class TransformerBlock:
    def __init__(self, weights, prefix, heads):
        self.norm1 = LayerNorm(weights[prefix+'.ln_1.weight'], weights[prefix+'.ln_1.bias'])
        self.norm2 = LayerNorm(weights[prefix+'.ln_2.weight'], weights[prefix+'.ln_2.bias'])
        self.attention = MultiHeadAttention(weights, prefix+'.attn', heads)
        self.fc1_weight = weights[prefix+'.mlp.c_fc.weight']  # [4D,D]
        self.fc1_bias = weights[prefix+'.mlp.c_fc.bias']
        self.fc2_weight = weights[prefix+'.mlp.c_proj.weight']  # [D,4D]
        self.fc2_bias = weights[prefix+'.mlp.c_proj.bias']
        self.gelu = GELU()

    def __call__(self, x, causal=False):
        # Given: normalize each token and calculate its attention update.
        update = self.attention(self.norm1(x), causal=causal)

        # TODO-04a: first residual addition. Name the result residual.
        # Add to the ORIGINAL x (pre-norm shortcut), not to norm1(x).
        residual = x + update  # [B,N,D]

        # Given: the second Norm and the exact checkpoint activation helper.
        # u follows the assessed encoder's naming (Norm 2 output).
        u = self.norm2(residual)

        # TODO-04b: MLP = GELU(u @ W1.T + b1) @ W2.T + b2.
        # hidden: [B,N,3072], mlp_update: [B,N,768] for the image tower.
        # Return residual + mlp_update. Both residual paths retain [B,N,D].
        hidden = u @ self.fc1_weight.T + self.fc1_bias  # [B,N,4D]
        activated = self.gelu(hidden)                   # exact OpenCLIP erf GELU
        mlp_update = activated @ self.fc2_weight.T + self.fc2_bias  # [B,N,D]
        return residual + mlp_update


class ImageEncoder:
    def __init__(self, weights):
        self.patch_weight = weights['visual.conv1.weight'].reshape(768, 3072)
        self.cls = weights['visual.class_embedding'].reshape(1, 1, 768)
        self.position = weights['visual.positional_embedding']  # [50,768]
        self.pre_norm = LayerNorm(weights['visual.ln_pre.weight'], weights['visual.ln_pre.bias'])
        self.blocks = [TransformerBlock(weights, 'visual.transformer.resblocks.' + str(i), 12)
                       for i in range(12)]
        self.post_norm = LayerNorm(weights['visual.ln_post.weight'], weights['visual.ln_post.bias'])
        self.projection = weights['visual.proj']  # [768,512], already [in,out]

    def patchify(self, images):
        """TODO-01. [B,3,224,224] -> [B,49,3072].

        Visit patches left to right, then top to bottom. Within a patch, flatten
        C,H,W in that order. Each 32x32 RGB patch contributes 3*32*32 values.
        Use reshape/transpose. Do not resize the already-prepared input.

        reshape splits H,W into (7,32) grid/patch axes:
            [B, 3, 7, 32, 7, 32] = (B, C, gh, ph, gw, pw)
        transpose(0,2,4,1,3,5) orders rows as [B, gh, gw, C, ph, pw], i.e.
        row-major scan of the 7x7 grid (left to right, then top to bottom) and
        C,H,W flattening inside each patch. Final reshape merges gh,gw and
        C,ph,pw: [B, 49, 3072].
        """
        B, C, H, W = images.shape
        gh, gw = H // 32, W // 32
        patches = images.reshape(B, C, gh, 32, gw, 32)
        patches = patches.transpose(0, 2, 4, 1, 3, 5)  # [B,gh,gw,C,32,32]
        return patches.reshape(B, gh * gw, C * 32 * 32)

    def embed(self, images):
        patches = self.patchify(images)  # [B,49,3072]

        # TODO-05a: project patches to [B,49,768]. There is no patch bias.
        # conv1.weight was reshaped to [768,3072] ([out,in]), so transpose it.
        patch_tokens = patches @ self.patch_weight.T  # [B,49,768]

        # Given: one supplied CLS row per image.
        cls = np.tile(self.cls, (images.shape[0], 1, 1))

        # TODO-05b: prepend CLS on the token axis, then add learned positions.
        # Return [B,50,768]. self.position broadcasts over B.
        tokens = np.concatenate([cls, patch_tokens], axis=1)  # [B,1+49,768]
        return tokens + self.position  # broadcast [50,768] across the batch

    def encode_tokens(self, images):
        """Provided assembly of token input and the 12 blocks; [B,50,768]."""
        x = self.pre_norm(self.embed(images))
        for block in self.blocks:
            x = block(x)
        return x

    def __call__(self, images):
        """TODO-06. Return one normalized output token [B,512] per image."""
        tokens = self.encode_tokens(images)

        # Select CLS, apply post_norm, and project with self.projection.
        # [B,50,768] -> [B,768] -> [B,512]. visual.proj is already [in,out].
        # Name the projected array output. The final unit-vector helper is given.
        cls_token = tokens[:, 0, :]              # CLS row is token index 0: [B,768]
        normed = self.post_norm(cls_token)       # separate post-LayerNorm: [B,768]
        output = normed @ self.projection        # [in,out] layout: NO transpose! [B,512]

        return unit_vector(output)
