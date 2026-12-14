use super::*;

fn local_array(scope: &mut Scope, elem: ElemType, length: usize) -> Variable {
    *scope.create_local_array(Type::scalar(elem), length)
}

#[test]
fn hopper_wgmma_emits_fp8_tf32_strided_and_register_a_without_spills() {
    let mut k = kernel("hopper_wgmma_variants");
    k.ruda_dim = RudaDim::new_1d(128);
    let smem_fp8 = *k.body.create_shared_array(Type::scalar(FloatKind::E4M3.into()), 4096, Some(1024));
    let smem_bf16 = *k.body.create_shared_array(Type::scalar(FloatKind::BF16.into()), 4096, Some(1024));
    let smem_tf32 = *k.body.create_shared_array(Type::scalar(FloatKind::F32.into()), 2048, Some(1024));
    let acc = local_array(&mut k.body, FloatKind::F32.into(), 32);
    let reg_a = local_array(&mut k.body, FloatKind::BF16.into(), 8);
    let out_buf = buffer(&mut k, Type::scalar(FloatKind::F32.into()), Visibility::ReadWrite);

    let zero = Variable::constant(ConstantValue::UInt(0), UIntKind::U32);
    let true_pred = Variable::constant(ConstantValue::Bool(true), ElemType::Bool);
    let desc_a = local(0, UIntKind::U64.into());
    let desc_b = local(1, UIntKind::U64.into());
    let desc_tf32 = local(2, UIntKind::U64.into());

    k.body.register(Instruction::new(
        CoopMma::Blackwell {
            kind: Tcgen05Op::WgmmaDescriptor,
            args: vec![smem_fp8, zero],
        },
        desc_a,
    ));
    k.body.register(Instruction::new(
        CoopMma::Blackwell {
            kind: Tcgen05Op::WgmmaDescriptorStrided { lbo: 128, sbo: 1024, swizzle: 1 },
            args: vec![smem_bf16, zero],
        },
        desc_b,
    ));
    k.body.register(Instruction::new(
        CoopMma::Blackwell {
            kind: Tcgen05Op::WgmmaDescriptor,
            args: vec![smem_tf32, zero],
        },
        desc_tf32,
    ));
    k.body.register(Instruction::new(
        CoopMma::Blackwell {
            kind: Tcgen05Op::WgmmaFp8 { n: 64, e5m2_a: false, e5m2_b: true },
            args: vec![acc, desc_a, desc_a, true_pred],
        },
        acc,
    ));
    k.body.register(Instruction::new(
        CoopMma::Blackwell {
            kind: Tcgen05Op::WgmmaKind { n: 64, kind: 2, a_mn: false, b_mn: false },
            args: vec![acc, desc_tf32, desc_tf32, true_pred],
        },
        acc,
    ));
    k.body.register(Instruction::new(
        CoopMma::Blackwell {
            kind: Tcgen05Op::WgmmaRegA { n: 64, kind: 1, b_mn: true },
            args: vec![acc, reg_a, desc_b, true_pred],
        },
        acc,
    ));

    let v0 = local(3, FloatKind::F32.into());
    load(&mut k.body, acc, zero, v0);
    store(&mut k.body, out_buf, Variable::builtin(Builtin::UnitPos, UIntKind::U32.into()), v0);

    let opts = PtxCompilationOptions {
        target: Some(PtxTarget { version: (8, 0), sm: 90 }),
    };
    let compiled = PtxCompiler
        .compile(k, &opts, ExecutionMode::Unchecked, UIntKind::U32.into())
        .unwrap();
    assert!(compiled.source.contains(".target sm_90a"));
    assert!(compiled.source.contains("wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e5m2"));
    assert!(compiled.source.contains("wgmma.mma_async.sync.aligned.m64n64k8.f32.tf32.tf32"));
    assert!(compiled.source.contains("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16"));
    assert!(!compiled.source.contains(".local"));
}

#[test]
fn blackwell_tcgen05_supports_variable_loads_stores_and_2cta_multicast() {
    let mut k = kernel("blackwell_2cta_and_tmem_store");
    k.ruda_dim = RudaDim::new_1d(128);
    k.options.cluster_dim = Some(RudaDim::new_1d(2));
    let smem_slot = *k.body.create_shared_array(Type::scalar(UIntKind::U32.into()), 4, Some(16));
    let smem_tile = *k.body.create_shared_array(Type::scalar(FloatKind::E4M3.into()), 4096, Some(1024));
    let barrier = *k.body.create_shared(OpaqueType::Barrier(BarrierLevel::Ruda));
    let elected = *k.body.create_local(Type::Scalar(ElemType::Bool.into()));
    k.body.register(Instruction::new(
        Comparison::Equal(BinaryOperator {
            lhs: Variable::builtin(Builtin::UnitPos, UIntKind::U32.into()),
            rhs: 0u32.into(),
        }),
        elected,
    ));
    k.body.register(BarrierOps::Init {
        barrier,
        is_elected: elected,
        arrival_count: 1u32.into(),
    });

    let zero = Variable::constant(ConstantValue::UInt(0), UIntKind::U32);
    let true_pred = Variable::constant(ConstantValue::Bool(true), ElemType::Bool);
    let dummy = local(0, UIntKind::U32.into());
    let addr = local(1, UIntKind::U32.into());
    let desc = local(2, UIntKind::U64.into());
    let seed = local_array(&mut k.body, FloatKind::F32.into(), 16);
    let loaded = local_array(&mut k.body, FloatKind::F32.into(), 16);
    let out_buf = buffer(&mut k, Type::scalar(FloatKind::F32.into()), Visibility::ReadWrite);

    k.body.register(Instruction::new(
        CoopMma::Blackwell {
            kind: Tcgen05Op::Allocate2Cta { columns: 128 },
            args: vec![smem_slot, zero],
        },
        dummy,
    ));
    load(&mut k.body, smem_slot, zero, addr);
    k.body.register(Instruction::new(
        CoopMma::Blackwell {
            kind: Tcgen05Op::Store { columns: 16 },
            args: vec![addr, seed],
        },
        dummy,
    ));
    k.body.register(Instruction::new(
        CoopMma::Blackwell {
            kind: Tcgen05Op::Descriptor,
            args: vec![smem_tile, zero],
        },
        desc,
    ));
    k.body.register(Instruction::new(
        CoopMma::Blackwell {
            kind: Tcgen05Op::Mma2Cta { n: 128, kind: 3, a_mn: false, b_mn: false },
            args: vec![addr, desc, desc, true_pred],
        },
        dummy,
    ));
    k.body.register(Instruction::new(
        CoopMma::Blackwell {
            kind: Tcgen05Op::Commit2Cta { multicast_mask: 0b11 },
            args: vec![barrier],
        },
        dummy,
    ));
    k.body.register(Instruction::new(
        CoopMma::Blackwell {
            kind: Tcgen05Op::Load { columns: 16 },
            args: vec![addr],
        },
        loaded,
    ));
    k.body.register(Instruction::new(
        CoopMma::Blackwell {
            kind: Tcgen05Op::Deallocate2Cta { columns: 128 },
            args: vec![addr],
        },
        dummy,
    ));

    let v0 = local(3, FloatKind::F32.into());
    load(&mut k.body, loaded, zero, v0);
    store(&mut k.body, out_buf, Variable::builtin(Builtin::UnitPos, UIntKind::U32.into()), v0);

    let opts = PtxCompilationOptions {
        target: Some(PtxTarget { version: (8, 8), sm: 100 }),
    };
    let compiled = PtxCompiler
        .compile(k, &opts, ExecutionMode::Unchecked, UIntKind::U32.into())
        .unwrap();
    assert!(compiled.source.contains(".reqnctapercluster 2, 1, 1"));
    assert!(compiled.source.contains("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32"));
    assert!(compiled.source.contains("tcgen05.st.sync.aligned.32x32b.x16.b32"));
    assert!(compiled.source.contains("tcgen05.wait::st.sync.aligned;"));
    assert!(compiled.source.contains("tcgen05.mma.cta_group::2.kind::f8f6f4"));
    assert!(compiled.source.contains("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64"));
    assert!(compiled.source.contains("tcgen05.ld.sync.aligned.32x32b.x16.b32"));
    assert!(compiled.source.contains("tcgen05.dealloc.cta_group::2.sync.aligned.b32"));
    assert!(!compiled.source.contains(".local"));
}
