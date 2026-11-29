//! Host-only export of the ruBLAS asynchronous tensor-core GEMM kernels to PTX.
//!
//! Every variant is lowered by the direct PTX backend for its architecture-specific target
//! (`sm_100a` for the tcgen05 kernel, `sm_90a` for the wgmma kernel) and written as
//! `<target>_<name>.ptx`, so `ptxas` can assemble and report registers and spills without a GPU.
//! Usage: `cargo run -p ruDNN --example gemm-ptx-export --features ptx-export -- <directory>`.
use std::{fs, path::{Path, PathBuf}};
use ruda_compiler::ptx::{PtxCompilationOptions, PtxCompiler, PtxTarget};
use ruda_core::{compiler::Compiler,
    ir::{FloatKind, UIntKind, ManagedVariable, Scope, Type, Variable, VariableKind},
    kernel::{KernelArg, KernelDefinition, KernelOptions, ScalarKernelArg, Visibility},
    launch::{ExecutionMode, RudaDim}};

struct Export {
    kernel: KernelDefinition,
    next_binding: u32,
    scalar_types: Vec<&'static str>,
}

impl Export {
    fn new(name: String, threads: u32) -> Self {
        let mut kernel = KernelDefinition {
            buffers: vec![], tensor_maps: vec![], scalars: vec![],
            ruda_dim: RudaDim::new_1d(threads), body: Scope::root(false),
            options: KernelOptions { kernel_name: name, ..Default::default() },
        };
        kernel.body.register_type::<usize>(UIntKind::U32.into());
        Self { kernel, next_binding: 0, scalar_types: vec![] }
    }

    fn buffer(&mut self, ty: Type, width: usize, write: bool) -> ManagedVariable {
        let id = self.next_binding;
        self.next_binding += 1;
        let ty = ty.with_vector_size(width);
        self.kernel.buffers.push(KernelArg { id, visibility: if write { Visibility::ReadWrite } else { Visibility::Read },
            ty, size: None, has_extended_meta: false });
        ManagedVariable::Plain(Variable::new(if write { VariableKind::GlobalOutputArray(id) } else { VariableKind::GlobalInputArray(id) }, ty))
    }

    fn tensor_map(&mut self, ty: Type) -> ManagedVariable {
        let id = self.next_binding;
        self.next_binding += 1;
        self.kernel.tensor_maps.push(KernelArg { id, visibility: Visibility::Read, ty, size: None, has_extended_meta: false });
        ManagedVariable::Plain(Variable::new(VariableKind::TensorMapInput(id), ty))
    }

    fn scalar(&mut self, kind: &'static str) -> ManagedVariable {
        let ty = match kind { "I" => Type::from(UIntKind::U32), "f" => Type::from(FloatKind::F32), _ => unreachable!() };
        let position = self.scalar_types.iter().position(|&t| t == kind).unwrap_or_else(|| {
            self.scalar_types.push(kind);
            self.kernel.scalars.push(ScalarKernelArg { ty: ty.storage_type(), count: 0 });
            self.scalar_types.len() - 1
        });
        let index = self.kernel.scalars[position].count;
        self.kernel.scalars[position].count += 1;
        ManagedVariable::Plain(Variable::new(VariableKind::GlobalScalar(index as u32), ty))
    }

    fn save(self, directory: &Path, sm: u32, index: &mut String) {
        let name = format!("sm{sm}_{}", self.kernel.options.kernel_name);
        let options = PtxCompilationOptions { target: Some(PtxTarget { version: (8, 7), sm }) };
        let code = PtxCompiler.compile(self.kernel, &options, ExecutionMode::Unchecked, UIntKind::U32.into())
            .unwrap_or_else(|error| panic!("{name}: {error:?}"));
        fs::write(directory.join(format!("{name}.ptx")), code.source).unwrap();
        index.push_str(&format!("{name}\t{}\t{}\n", code.ruda_dim.x, code.shared_memory_bytes));
        println!("exported {name} ({} bytes shared)", code.shared_memory_bytes);
    }
}

/// One GEMM launch configuration: `(bn, partitions, epilogue, batched)`.
const VARIANTS: [(usize, usize, bool, bool); 6] = [
    (128, 1, false, false), (256, 1, false, false), (256, 1, true, false),
    (128, 1, false, true), (128, 4, false, false), (256, 2, false, false),
];

fn main() {
    let directory = PathBuf::from(std::env::args().nth(1).expect("output directory"));
    fs::create_dir_all(&directory).unwrap();
    let mut index = String::new();
    let bf = Type::from(FloatKind::BF16);
    let hp = Type::from(FloatKind::F16);
    let fp = Type::from(FloatKind::F32);
    for (input, input_name) in [(bf, "bf16"), (hp, "f16")] {
        let bf16 = input_name == "bf16";
        for (bn, partitions, epilogue, batched) in VARIANTS {
            // Split-K writes FP32 partials; otherwise the output keeps the input precision.
            let output = if partitions > 1 { fp } else { input };
            let (batch_shape, batch_a, batch_b) = if batched { (vec![2usize], vec![1usize], vec![1usize]) } else { (vec![], vec![], vec![]) };
            let suffix = format!("{input_name}_{bn}_p{partitions}{}{}", if epilogue { "_bias" } else { "" }, if batched { "_batched" } else { "" });
            for blackwell in [true, false] {
                let (threads, width, kernel, sm) = if blackwell { (192, 8, "blackwell_ws", 100) } else { (384, 2, "hopper", 90) };
                let mut e = Export::new(format!("{kernel}_{suffix}"), threads);
                let a = e.tensor_map(input); let b = e.tensor_map(input);
                let out = e.buffer(output, width, true); let bias = e.buffer(output, 1, false);
                let m = e.scalar("I"); let n = e.scalar("I"); let k = e.scalar("I"); let pk = e.scalar("I"); let workers = e.scalar("I");
                let alpha = e.scalar("f"); let beta = e.scalar("f"); let br = e.scalar("I"); let bc = e.scalar("I");
                let stages = rublas::tensor_matmul::export_async_stages(bn);
                macro_rules! expand { ($kernel:ident, $input:ty, $output:ty) => {{
                    rublas::tensor_matmul::$kernel::expand::<$input, $output>(&mut e.kernel.body,
                        a.into(), b.into(), out.into(), bias.into(), m.into(), n.into(), k.into(), pk.into(), workers.into(),
                        alpha.into(), beta.into(), br.into(), bc.into(), input.storage_type(), output.storage_type(),
                        bn, stages, bf16, partitions, epilogue, epilogue, batch_shape.clone(), batch_a.clone(), batch_b.clone());
                }}; }
                macro_rules! by_types { ($kernel:ident) => {
                    match (bf16, partitions > 1) {
                        (true, false) => expand!($kernel, half::bf16, half::bf16),
                        (true, true) => expand!($kernel, half::bf16, f32),
                        (false, false) => expand!($kernel, half::f16, half::f16),
                        (false, true) => expand!($kernel, half::f16, f32),
                    }
                }; }
                if blackwell { by_types!(export_blackwell_gemm_ws); } else { by_types!(export_hopper_gemm); }
                e.save(&directory, sm, &mut index);
            }
        }
    }
    fs::write(directory.join("index.tsv"), index).unwrap();
}
