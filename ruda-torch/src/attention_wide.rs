//! FA2-style prefill for A100-class GPUs: 128 query rows x 64 keys per CTA,
//! four warps, each warp owns two m16 query tiles so every K/V fragment feeds
//! two tensor-core MMAs. Q stays in shared memory (reloaded per k16 step), P stays
//! in registers. Interior blocks skip all masking; the softmax scale is folded
//! into a single FFMA before ex2. Causal CTAs run longest-first.
use super::*;

#[ruda(fast_math = FastMath::ReducedPrecision.into())]
fn exp2_fast(value: f32) -> f32 {
    f32::powf(2.0f32, value)
}

#[ruda]
fn stage_rows<F: Float + RudaElement>(source_array: &Array<F>, stage: &mut SharedMemory<F>,
    unit: usize, base_row: usize, row_limit: usize, base_offset: usize, target_offset: usize,
    #[comptime] rows: usize, #[comptime] width: usize, #[comptime] row_stride: usize) {
    if comptime!(row_stride==width) && base_row+rows<=row_limit {
        let base=base_offset+base_row*row_stride;
        #[unroll] for i in 0usize..(rows*width/8/128) {
            let index=(unit+i*128)*8;
            let target=target_offset+index/width*(width+8)+index%width;
            barrier::copy_async(&source_array.slice(base+index,base+index+8),&mut stage.slice_mut(target,target+8),8u32);
        }
    } else {
    #[unroll] for i in 0usize..(rows*width/8/128) {
        let index=(unit+i*128)*8;
        let row=index/width;let col=index%width;
        let mut source=0usize;let mut length=0usize;
        if base_row+row<row_limit {
            source=base_offset+(base_row+row)*row_stride+col;
            length=8;
        }
        let target=target_offset+row*(width+8)+col;
        barrier::copy_async_checked(&source_array.slice(source,source+length),&mut stage.slice_mut(target,target+8),8u32);
    }
    }
}

#[ruda(launch)]
pub(super) fn flash_wide<F: Float + RudaElement>(
    query: &Array<F>, keys: &Array<F>, values: &Array<F>, output: &mut Array<Vector<F,Const<2>>>, stats: &mut Array<f32>,
    queries: u32, key_count: u32, heads: u32, kv_heads: u32, scale: f32, scale_log2: f32, window: u32,
    #[comptime] width: usize, #[comptime] causal: bool, #[comptime] stages: usize, #[comptime] sliding: bool,
    #[comptime] q_strides: Vec<usize>, #[comptime] k_strides: Vec<usize>, #[comptime] v_strides: Vec<usize>,
) {
    let lane=UNIT_POS_X as usize;
    let warp=UNIT_POS_Y as usize;
    let unit=warp*32+lane;
    let head=RUDA_POS_Y as usize;
    let batch=RUDA_POS_Z as usize;
    let mut block_index=RUDA_POS_X as usize;
    if comptime!(causal) {block_index=(queries as usize+127)/128-1-block_index;}
    let query_base=block_index*128;
    let stride=comptime!(width+8);
    let mut qs=SharedMemory::<F>::new_aligned(128*stride,32usize);
    let mut ks=SharedMemory::<F>::new_aligned(64*stride*stages,32usize);
    let mut vs=SharedMemory::<F>::new_aligned(64*stride*stages,32usize);
    let kv_head=head/(heads/kv_heads) as usize;
    let q_plane=batch*heads as usize+head;
    let q_offset=batch*comptime!(q_strides[0])+head*comptime!(q_strides[1]);
    let k_offset=batch*comptime!(k_strides[0])+kv_head*comptime!(k_strides[1]);
    let v_offset=batch*comptime!(v_strides[0])+kv_head*comptime!(v_strides[1]);
    let mut end=key_count as usize;
    if comptime!(causal) {end=usize::min(end,query_base+128);}
    let blocks=(end+63)/64;
    let mut start_block=0usize;
    if comptime!(sliding) {
        let w=window as usize;
        if query_base+1>w {start_block=(query_base+1-w)/64;}
    }
    stage_rows(query,&mut qs,unit,query_base,queries as usize,q_offset,0usize,128usize,width,comptime!(q_strides[2]));
    if start_block<blocks {
        let init_bank=(start_block%stages)*64*stride;
        stage_rows(keys,&mut ks,unit,start_block*64,key_count as usize,k_offset,init_bank,64usize,width,comptime!(k_strides[2]));
        if comptime!(stages==2) {
            stage_rows(values,&mut vs,unit,start_block*64,key_count as usize,v_offset,init_bank,64usize,width,comptime!(v_strides[2]));
        }
    }
    barrier::commit_copy_group();
    let def=cmma::MmaDefinition::<F,F,f32>::new(16usize,8usize,16usize);
    let mut accumulators=Sequence::<Vector<f32,Const<4>>>::new();
    #[unroll] for _ in 0usize..(2*width/8) {
        accumulators.push(Vector::new(0.0f32));
    }
    // Four rows per thread: (m tile, row half). Maximum is in raw (unscaled) score units.
    let mut maximum=Array::<f32>::new(4usize);
    let mut denominator=Array::<f32>::new(4usize);
    #[unroll] for r in 0usize..4 {maximum[r]=f32::cast_from(f32::NEG_INFINITY);denominator[r]=0.0f32;}
    if start_block>=blocks {barrier::wait_copy_group(0u32);}
    for block in start_block..blocks {
        let key_base=block*64;
        let bank=(block%stages)*64*stride;
        barrier::wait_copy_group(0u32);
        sync_ruda();
        if comptime!(stages==2) {
            if key_base+64<end {
                let next=((block+1)%stages)*64*stride;
                stage_rows(keys,&mut ks,unit,key_base+64,key_count as usize,k_offset,next,64usize,width,comptime!(k_strides[2]));
                stage_rows(values,&mut vs,unit,key_base+64,key_count as usize,v_offset,next,64usize,width,comptime!(v_strides[2]));
                barrier::commit_copy_group();
            }
        } else {
            stage_rows(values,&mut vs,unit,key_base,key_count as usize,v_offset,0usize,64usize,width,comptime!(v_strides[2]));
            barrier::commit_copy_group();
        }
        let mut scores=Sequence::<Vector<f32,Const<4>>>::new();
        #[unroll] for _ in 0usize..16 {
            scores.push(Vector::new(0.0f32));
        }
        #[unroll] for d in 0usize..(width/16) {
            let mut qa=Sequence::<Vector<F,Const<8>>>::new();
            #[unroll] for mi in 0usize..2 {
                let start=(warp*32+mi*16+lane%16)*stride+d*16+(lane/16)*8;
                qa.push(def.load_matrix_vector::<F,Const<8>>(&qs.slice(start,start+8),4usize,false));
            }
            #[unroll] for pair in 0usize..4 {
                let start=bank+((pair*2+lane/16)*8+lane%8)*stride+d*16+(lane/8%2)*8;
                let k4=def.load_matrix_vector::<F,Const<8>>(&ks.slice(start,start+8),4usize,false);
                #[unroll] for half in 0usize..2 {
                    let mut key=Vector::<F,Const<4>>::empty();
                    #[unroll] for j in 0usize..4 {key[j]=k4[half*4+j];}
                    #[unroll] for mi in 0usize..2 {
                        let score=scores.index_mut(mi*8+pair*2+half);
                        def.execute_vectors_inplace(&qa[mi],&key,score);
                    }
                }
            }
        }
        // Only the causal diagonal, sliding left-edge, and sequence tails need element masks.
        let mut full=key_base+64<=key_count as usize && query_base+128<=queries as usize;
        if comptime!(causal) {full=full && key_base+64<=query_base+1;}
        if comptime!(sliding) {full=full && query_base+128<=key_base+window as usize;}
        if !full {
            #[unroll] for mi in 0usize..2 {
                #[unroll] for tile in 0usize..8 {
                    let score=scores.index_mut(mi*8+tile);
                    #[unroll] for row in 0usize..2 {
                        let position=query_base+warp*32+mi*16+lane/4+row*8;
                        #[unroll] for j in 0usize..2 {
                            let column=key_base+tile*8+(lane%4)*2+j;
                            let mut valid=position<queries as usize && column<key_count as usize;
                            if comptime!(causal) {valid=valid && column<=position;}
                            if comptime!(sliding) {valid=valid && column+window as usize>position;}
                            if !valid {score[row*2+j]=f32::cast_from(f32::NEG_INFINITY);}
                        }
                    }
                }
            }
        }
        let mut probabilities=Sequence::<Vector<F,Const<4>>>::new();
        #[unroll] for _ in 0usize..16 {probabilities.push(Vector::empty());}
        let mut rescale=Array::<f32>::new(4usize);
        #[unroll] for mi in 0usize..2 {
            #[unroll] for row in 0usize..2 {
                let r=mi*2+row;
                let mut next=maximum[r];
                #[unroll] for tile in 0usize..8 {
                    let score=scores[mi*8+tile];next=f32::max(next,f32::max(score[row*2],score[row*2+1]));
                }
                next=f32::max(next,plane_shuffle_xor(next,1u32));
                next=f32::max(next,plane_shuffle_xor(next,2u32));
                if next==f32::cast_from(f32::NEG_INFINITY) {next=0.0f32;}
                let shift=-next*scale_log2;
                let previous_scale=exp2_fast(fma(maximum[r],scale_log2,shift));
                let mut sum=0.0f32;
                #[unroll] for tile in 0usize..8 {
                    let score=scores[mi*8+tile];
                    #[unroll] for j in 0usize..2 {
                        let value=exp2_fast(fma(score[row*2+j],scale_log2,shift));sum+=value;
                        probabilities.index_mut(mi*8+tile)[row*2+j]=F::cast_from(value);
                    }
                }
                sum+=plane_shuffle_xor(sum,1u32);sum+=plane_shuffle_xor(sum,2u32);
                denominator[r]=fma(denominator[r],previous_scale,sum);
                maximum[r]=next;rescale[r]=previous_scale;
            }
        }
        if comptime!(stages==1) {
            barrier::wait_copy_group(0u32);
            sync_ruda();
            if key_base+64<end {
                stage_rows(keys,&mut ks,unit,key_base+64,key_count as usize,k_offset,0usize,64usize,width,comptime!(k_strides[2]));
                barrier::commit_copy_group();
            }
        }
        #[unroll] for tile in 0usize..4 {
            let mut probability=Sequence::<Vector<F,Const<8>>>::new();
            #[unroll] for mi in 0usize..2 {
                let mut p=Vector::<F,Const<8>>::empty();
                #[unroll] for j in 0usize..4 {
                    p[j]=probabilities[mi*8+tile*2][j];
                    p[4+j]=probabilities[mi*8+tile*2+1][j];
                }
                probability.push(p);
            }
            #[unroll] for d in 0usize..(width/16) {
                let start=bank+(tile*16+lane%16)*stride+(d*2+lane/16)*8;
                let v4=def.load_matrix_vector::<F,Const<8>>(&vs.slice(start,start+8),4usize,true);
                #[unroll] for half in 0usize..2 {
                    let mut value=Vector::<F,Const<4>>::empty();
                    #[unroll] for j in 0usize..4 {value[j]=v4[half*4+j];}
                    #[unroll] for mi in 0usize..2 {
                        let acc=accumulators.index_mut(mi*(width/8)+d*2+half);
                        if comptime!(tile==0) {
                            #[unroll] for row in 0usize..2 {
                                #[unroll] for j in 0usize..2 {acc[row*2+j]=acc[row*2+j]*rescale[mi*2+row];}
                            }
                        }
                        def.execute_vectors_inplace(&probability[mi],&value,acc);
                    }
                }
            }
        }
    }
    #[unroll] for mi in 0usize..2 {
        #[unroll] for row in 0usize..2 {
            let r=mi*2+row;
            let position=query_base+warp*32+mi*16+lane/4+row*8;
            if position<queries as usize {
                let offset=q_plane*queries as usize+position;
                if lane%4==0 {stats[offset*2]=maximum[r]*scale;stats[offset*2+1]=denominator[r];}
                let mut inverse=0.0f32;
                if denominator[r]!=0.0f32 {inverse=1.0f32/denominator[r];}
                #[unroll] for d in 0usize..(width/8) {
                    let acc=accumulators[mi*(width/8)+d];
                    let mut result=Vector::<F,Const<2>>::empty();
                    #[unroll] for j in 0usize..2 {
                        result[j]=F::cast_from(acc[row*2+j]*inverse);
                    }
                    output[offset*(width/2)+d*4+lane%4]=result;
                }
            }
        }
    }
}
