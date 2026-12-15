//! UNet 2D conditionné de candle-transformers 0.11 (`stable_diffusion::unet_2d`),
//! repris ici pour ajouter le conditionnement additionnel de SDXL que candle
//! n'implémente pas : `add_embedding(concat(embedding poolé du texte, time_proj(time ids)))`
//! est ajouté à l'embedding du timestep, comme `addition_embed_type = "text_time"` de
//! diffusers. Sans lui, un UNet SDXL ignore une partie de son conditionnement
//! (qualité nettement dégradée). Le reste du code est inchangé (licence MIT/Apache-2.0
//! de candle).
use candle_core::{Device, Result, Tensor};
use candle_nn as nn;
use candle_nn::Module;
use candle_transformers::models::stable_diffusion::embeddings::{TimestepEmbedding, Timesteps};
use candle_transformers::models::stable_diffusion::unet_2d::{BlockConfig, UNet2DConditionModelConfig};
use candle_transformers::models::stable_diffusion::unet_2d_blocks::*;
use candle_transformers::models::with_tracing::{conv2d, Conv2d};

/// Dimension de l'embedding sinusoïdal de chaque time id (diffusers `addition_time_embed_dim`).
const ADD_TIME_DIM: usize = 256;

#[derive(Debug)]
enum UNetDownBlock {
    Basic(DownBlock2D),
    CrossAttn(CrossAttnDownBlock2D),
}

#[derive(Debug)]
enum UNetUpBlock {
    Basic(UpBlock2D),
    CrossAttn(CrossAttnUpBlock2D),
}

#[derive(Debug)]
pub struct UNet2DConditionModel {
    conv_in: Conv2d,
    time_proj: Timesteps,
    time_embedding: TimestepEmbedding,
    down_blocks: Vec<UNetDownBlock>,
    mid_block: UNetMidBlock2DCrossAttn,
    up_blocks: Vec<UNetUpBlock>,
    conv_norm_out: nn::GroupNorm,
    conv_out: Conv2d,
    /// Conditionnement additionnel SDXL (`addition_embed_type = "text_time"`).
    add_time_proj: Option<Timesteps>,
    add_embedding: Option<TimestepEmbedding>,
    config: UNet2DConditionModelConfig,
    /// Répartition sur deux GPU : `up_blocks[0]` (≈ 45 % des poids SDXL) vit sur cet
    /// appareil, le reste sur celui de `vs` ; les activations font l'aller-retour.
    split: Option<(Device, Device)>,
}

impl UNet2DConditionModel {
    pub fn new(
        vs: nn::VarBuilder,
        vs_second: Option<nn::VarBuilder>,
        in_channels: usize,
        out_channels: usize,
        use_flash_attn: bool,
        config: UNet2DConditionModelConfig,
    ) -> Result<Self> {
        let n_blocks = config.blocks.len();
        let b_channels = config.blocks[0].out_channels;
        let bl_channels = config.blocks.last().unwrap().out_channels;
        let bl_attention_head_dim = config.blocks.last().unwrap().attention_head_dim;
        let time_embed_dim = b_channels * 4;
        let conv_cfg = nn::Conv2dConfig {
            padding: 1,
            ..Default::default()
        };
        let conv_in = conv2d(in_channels, b_channels, 3, conv_cfg, vs.pp("conv_in"))?;

        let time_proj = Timesteps::new(b_channels, config.flip_sin_to_cos, config.freq_shift);
        let time_embedding =
            TimestepEmbedding::new(vs.pp("time_embedding"), b_channels, time_embed_dim)?;

        let vs_db = vs.pp("down_blocks");
        let down_blocks = (0..n_blocks)
            .map(|i| {
                let BlockConfig {
                    out_channels,
                    use_cross_attn,
                    attention_head_dim,
                } = config.blocks[i];

                // Enable automatic attention slicing if the config sliced_attention_size is set to 0.
                let sliced_attention_size = match config.sliced_attention_size {
                    Some(0) => Some(attention_head_dim / 2),
                    _ => config.sliced_attention_size,
                };

                let in_channels = if i > 0 {
                    config.blocks[i - 1].out_channels
                } else {
                    b_channels
                };
                let db_cfg = DownBlock2DConfig {
                    num_layers: config.layers_per_block,
                    resnet_eps: config.norm_eps,
                    resnet_groups: config.norm_num_groups,
                    add_downsample: i < n_blocks - 1,
                    downsample_padding: config.downsample_padding,
                    ..Default::default()
                };
                if let Some(transformer_layers_per_block) = use_cross_attn {
                    let config = CrossAttnDownBlock2DConfig {
                        downblock: db_cfg,
                        attn_num_head_channels: attention_head_dim,
                        cross_attention_dim: config.cross_attention_dim,
                        sliced_attention_size,
                        use_linear_projection: config.use_linear_projection,
                        transformer_layers_per_block,
                    };
                    let block = CrossAttnDownBlock2D::new(
                        vs_db.pp(i.to_string()),
                        in_channels,
                        out_channels,
                        Some(time_embed_dim),
                        use_flash_attn,
                        config,
                    )?;
                    Ok(UNetDownBlock::CrossAttn(block))
                } else {
                    let block = DownBlock2D::new(
                        vs_db.pp(i.to_string()),
                        in_channels,
                        out_channels,
                        Some(time_embed_dim),
                        db_cfg,
                    )?;
                    Ok(UNetDownBlock::Basic(block))
                }
            })
            .collect::<Result<Vec<_>>>()?;

        // https://github.com/huggingface/diffusers/blob/a76f2ad538e73b34d5fe7be08c8eb8ab38c7e90c/src/diffusers/models/unet_2d_condition.py#L462
        let mid_transformer_layers_per_block = match config.blocks.last() {
            None => 1,
            Some(block) => block.use_cross_attn.unwrap_or(1),
        };
        let mid_cfg = UNetMidBlock2DCrossAttnConfig {
            resnet_eps: config.norm_eps,
            output_scale_factor: config.mid_block_scale_factor,
            cross_attn_dim: config.cross_attention_dim,
            attn_num_head_channels: bl_attention_head_dim,
            resnet_groups: Some(config.norm_num_groups),
            use_linear_projection: config.use_linear_projection,
            transformer_layers_per_block: mid_transformer_layers_per_block,
            ..Default::default()
        };

        let mid_block = UNetMidBlock2DCrossAttn::new(
            vs.pp("mid_block"),
            bl_channels,
            Some(time_embed_dim),
            use_flash_attn,
            mid_cfg,
        )?;

        let vs_ub = vs.pp("up_blocks");
        let vs_ub2 = vs_second.as_ref().map(|v| v.pp("up_blocks"));
        let up_blocks = (0..n_blocks)
            .map(|i| {
                let BlockConfig {
                    out_channels,
                    use_cross_attn,
                    attention_head_dim,
                } = config.blocks[n_blocks - 1 - i];

                // Enable automatic attention slicing if the config sliced_attention_size is set to 0.
                let sliced_attention_size = match config.sliced_attention_size {
                    Some(0) => Some(attention_head_dim / 2),
                    _ => config.sliced_attention_size,
                };

                let prev_out_channels = if i > 0 {
                    config.blocks[n_blocks - i].out_channels
                } else {
                    bl_channels
                };
                let in_channels = {
                    let index = if i == n_blocks - 1 {
                        0
                    } else {
                        n_blocks - i - 2
                    };
                    config.blocks[index].out_channels
                };
                let ub_cfg = UpBlock2DConfig {
                    num_layers: config.layers_per_block + 1,
                    resnet_eps: config.norm_eps,
                    resnet_groups: config.norm_num_groups,
                    add_upsample: i < n_blocks - 1,
                    ..Default::default()
                };
                if let Some(transformer_layers_per_block) = use_cross_attn {
                    let config = CrossAttnUpBlock2DConfig {
                        upblock: ub_cfg,
                        attn_num_head_channels: attention_head_dim,
                        cross_attention_dim: config.cross_attention_dim,
                        sliced_attention_size,
                        use_linear_projection: config.use_linear_projection,
                        transformer_layers_per_block,
                    };
                    let vb = match (&vs_ub2, i) {
                        (Some(v), 0) => v.pp(i.to_string()),
                        _ => vs_ub.pp(i.to_string()),
                    };
                    let block = CrossAttnUpBlock2D::new(
                        vb,
                        in_channels,
                        prev_out_channels,
                        out_channels,
                        Some(time_embed_dim),
                        use_flash_attn,
                        config,
                    )?;
                    Ok(UNetUpBlock::CrossAttn(block))
                } else {
                    let vb = match (&vs_ub2, i) {
                        (Some(v), 0) => v.pp(i.to_string()),
                        _ => vs_ub.pp(i.to_string()),
                    };
                    let block = UpBlock2D::new(
                        vb,
                        in_channels,
                        prev_out_channels,
                        out_channels,
                        Some(time_embed_dim),
                        ub_cfg,
                    )?;
                    Ok(UNetUpBlock::Basic(block))
                }
            })
            .collect::<Result<Vec<_>>>()?;

        let conv_norm_out = nn::group_norm(
            config.norm_num_groups,
            b_channels,
            config.norm_eps,
            vs.pp("conv_norm_out"),
        )?;
        let conv_out = conv2d(b_channels, out_channels, 3, conv_cfg, vs.pp("conv_out"))?;
        // Présent dans les poids SDXL : embedding poolé du texte + tailles (time ids).
        let (add_time_proj, add_embedding) = if vs.contains_tensor("add_embedding.linear_1.weight") {
            let in_dim = vs.pp("add_embedding").pp("linear_1").get_unchecked("weight")?.dim(1)?;
            (
                Some(Timesteps::new(ADD_TIME_DIM, config.flip_sin_to_cos, config.freq_shift)),
                Some(TimestepEmbedding::new(vs.pp("add_embedding"), in_dim, time_embed_dim)?),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            conv_in,
            time_proj,
            time_embedding,
            down_blocks,
            mid_block,
            up_blocks,
            conv_norm_out,
            conv_out,
            add_time_proj,
            add_embedding,
            config,
            split: vs_second.map(|v| (vs.device().clone(), v.device().clone())),
        })
    }

    /// `added` : pour SDXL, (embedding poolé du 2e encodeur [B, 1280], time ids [B, 6]).
    pub fn forward(
        &self,
        xs: &Tensor,
        timestep: f64,
        encoder_hidden_states: &Tensor,
        added: Option<(&Tensor, &Tensor)>,
    ) -> Result<Tensor> {
        let (bsize, _channels, height, width) = xs.dims4()?;
        let device = xs.device();
        let n_blocks = self.config.blocks.len();
        let num_upsamplers = n_blocks - 1;
        let default_overall_up_factor = 2usize.pow(num_upsamplers as u32);
        let forward_upsample_size =
            height % default_overall_up_factor != 0 || width % default_overall_up_factor != 0;
        // 0. center input if necessary
        let xs = if self.config.center_input_sample {
            ((xs * 2.0)? - 1.0)?
        } else {
            xs.clone()
        };
        // 1. time
        let emb = (Tensor::ones(bsize, xs.dtype(), device)? * timestep)?;
        let emb = self.time_proj.forward(&emb)?;
        let mut emb = self.time_embedding.forward(&emb)?;
        if let (Some(proj), Some(add), Some((pooled, time_ids))) = (&self.add_time_proj, &self.add_embedding, added) {
            let n = time_ids.dim(1)?;
            let t = proj.forward(&time_ids.flatten_all()?)?.reshape((bsize, n * ADD_TIME_DIM))?;
            let aug = Tensor::cat(&[pooled.to_dtype(emb.dtype())?, t.to_dtype(emb.dtype())?], 1)?;
            emb = (emb + add.forward(&aug)?)?;
        }
        // 2. pre-process
        let xs = self.conv_in.forward(&xs)?;
        // 3. down
        let mut down_block_res_xs = vec![xs.clone()];
        let mut xs = xs;
        for down_block in self.down_blocks.iter() {
            let (_xs, res_xs) = match down_block {
                UNetDownBlock::Basic(b) => b.forward(&xs, Some(&emb))?,
                UNetDownBlock::CrossAttn(b) => {
                    b.forward(&xs, Some(&emb), Some(encoder_hidden_states))?
                }
            };
            down_block_res_xs.extend(res_xs);
            xs = _xs;
        }


        // 4. mid
        let xs = self
            .mid_block
            .forward(&xs, Some(&emb), Some(encoder_hidden_states))?;
        // 5. up
        let mut xs = xs;
        let mut upsample_size = None;
        for (i, up_block) in self.up_blocks.iter().enumerate() {
            let n_resnets = match up_block {
                UNetUpBlock::Basic(b) => b.resnets.len(),
                UNetUpBlock::CrossAttn(b) => b.upblock.resnets.len(),
            };
            let res_xs = down_block_res_xs.split_off(down_block_res_xs.len() - n_resnets);
            if i < n_blocks - 1 && forward_upsample_size {
                let (_, _, h, w) = down_block_res_xs.last().unwrap().dims4()?;
                upsample_size = Some((h, w))
            }
            // Bloc 0 sur le second GPU : on y transfère ses entrées (quelques Mo).
            let remote = match (&self.split, i) {
                (Some((_, d2)), 0) => Some(d2),
                _ => None,
            };
            let (emb_r, ehs_r, res_r);
            let (emb_i, ehs_i, res_i) = if let Some(d2) = remote {
                xs = crate::models::move_to(&xs, d2)?;
                emb_r = crate::models::move_to(&emb, d2)?;
                ehs_r = crate::models::move_to(encoder_hidden_states, d2)?;
                res_r = res_xs.iter().map(|t| crate::models::move_to(t, d2)).collect::<Result<Vec<_>>>()?;
                (&emb_r, &ehs_r, &res_r)
            } else {
                (&emb, encoder_hidden_states, &res_xs)
            };
            xs = match up_block {
                UNetUpBlock::Basic(b) => b.forward(&xs, res_i, Some(emb_i), upsample_size)?,
                UNetUpBlock::CrossAttn(b) => b.forward(
                    &xs,
                    res_i,
                    Some(emb_i),
                    upsample_size,
                    Some(ehs_i),
                )?,
            };
            if let (Some((d1, _)), Some(_)) = (&self.split, remote) {
                xs = crate::models::move_to(&xs, d1)?;
            }
        }
        // 6. post-process
        let xs = self.conv_norm_out.forward(&xs)?;
        let xs = nn::ops::silu(&xs)?;
        self.conv_out.forward(&xs)
    }
}
