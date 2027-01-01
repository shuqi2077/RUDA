#![forbid(unsafe_code)]

use ruda_kernel::dsl::ir::{ElemType, FloatKind};
use ruda_kernel::dsl::prelude::*;
use ruda_kernel::quantization::{
    dequantize, quantize,
    scheme::{QuantLevel, QuantScheme},
};
use ruda_test_runtime::TestRuntime;

fn raw_binding(
    client: &ComputeClient<TestRuntime>,
    bytes: usize,
    shape: &[usize],
    strides: &[usize],
) -> TensorBinding<TestRuntime> {
    TensorBinding {
        handle: client.empty(bytes).binding(),
        strides: strides.into(),
        shape: shape.into(),
        runtime: Default::default(),
    }
}

#[test]
fn dequantize_rejects_forged_scales_and_mismatched_bindings() {
    let client = TestRuntime::client(&Default::default());
    let n = 4096;
    let scheme = QuantScheme::default().with_level(QuantLevel::block([2]));
    let f32_storage: StorageType = ElemType::Float(FloatKind::F32).into();

    let values = raw_binding(&client, n * 4, &[n], &[1]);
    let out_handle = client.empty(n * 16);
    let output = TensorBinding::<TestRuntime> {
        handle: out_handle.clone().binding(),
        strides: [1].into(),
        shape: [n * 4].into(),
        runtime: Default::default(),
    };

    // Issue #3 reproducer: 4-byte scales buffer claiming 2n elements spaced 1 << 17 apart.
    let forged_scales = raw_binding(&client, 4, &[n * 2], &[1 << 17]);
    assert!(
        dequantize::launch_ref(
            &client,
            values.clone(),
            output.clone(),
            forged_scales,
            &scheme,
            f32_storage,
        )
        .is_err()
    );

    // Undersized scales shape (1 element for a block-scaled 16384-element tensor).
    let short_scales = raw_binding(&client, 4, &[1], &[1]);
    assert!(
        dequantize::launch_ref(
            &client,
            values.clone(),
            output.clone(),
            short_scales,
            &scheme,
            f32_storage,
        )
        .is_err()
    );

    // Forged values buffer smaller than claimed shape/strides.
    let valid_scales = raw_binding(&client, n * 2 * 4, &[n * 2], &[1]);
    let forged_values = raw_binding(&client, 4, &[n], &[1]);
    assert!(
        dequantize::launch_ref(
            &client,
            forged_values,
            output.clone(),
            valid_scales.clone(),
            &scheme,
            f32_storage,
        )
        .is_err()
    );

    // Overlapping writable output strides.
    let overlapping_output = raw_binding(&client, n * 16, &[n * 4], &[0]);
    assert!(
        dequantize::launch_ref(
            &client,
            values,
            overlapping_output,
            valid_scales,
            &scheme,
            f32_storage,
        )
        .is_err()
    );

    assert!(client.read_one(out_handle).is_ok());
}

#[test]
fn quantize_rejects_forged_and_mismatched_bindings() {
    let client = TestRuntime::client(&Default::default());
    let n = 64;
    let scheme = QuantScheme::default().with_level(QuantLevel::block([4]));
    let f32_elem = ElemType::Float(FloatKind::F32);

    let input = raw_binding(&client, n * 16, &[n * 4], &[1]);
    let output = raw_binding(&client, n * 4, &[n], &[1]);
    let forged_scale = raw_binding(&client, 4, &[n], &[1 << 16]);
    let out_scale = raw_binding(&client, n * 4, &[n], &[1]);

    assert!(
        quantize::launch_ref(
            &client,
            input.clone(),
            output.clone(),
            forged_scale,
            out_scale.clone(),
            &scheme,
            f32_elem,
        )
        .is_err()
    );

    let valid_scale = raw_binding(&client, n * 4, &[n], &[1]);
    let forged_out_scale = raw_binding(&client, 4, &[n], &[1]);
    assert!(
        quantize::launch_ref(
            &client,
            input,
            output,
            valid_scale,
            forged_out_scale,
            &scheme,
            f32_elem,
        )
        .is_err()
    );
}
